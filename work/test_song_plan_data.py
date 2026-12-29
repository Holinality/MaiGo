"""Whole-song examples must preserve the source audit and split boundaries."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from song_plan_data import _arrays, songs
from structure_analyzer_v041 import ROLE_INDEX


class SongPlanDataTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.chart = str(self.root / 'DX' / 'maidata.txt')
        self.audit = self.root / 'source-audit.json'
        self.row = dict(chart=self.chart, split='train', audio_sha256='a' * 64,
                        difficulty=2, plan_file='easy.plan.npz', audio_frames=350)
        self.label = dict(chart=self.chart, difficulty=2, status='weak',
                          chart_type='dx', constant=5)
        self.plan = dict(bar_audio=np.zeros((2, 112), np.float32),
                         mert_bar_audio=np.zeros((2, 1024), np.float16),
                         bar_times=np.array([[0., 2.], [2., 4.]]),
                         section_roles=np.zeros(2, np.int64),
                         plan_valid=np.array([True, False]),
                         plan_target=np.ones((2, 12), np.float32),
                         rhythm_target=np.zeros((2, 16), np.float32))
        np.savez_compressed(self.root / self.row['plan_file'], **self.plan)

    def write(self, rows, labels=None, sections=None):
        snapshot = dict(charts=labels if labels is not None else [self.label],
                        section_annotations=sections or {})
        self.audit.write_text(json.dumps(snapshot), encoding='utf-8')
        (self.root / 'index.jsonl').write_text(
            ''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

    def many(self):
        rows, labels = [], []
        for i in range(13):
            chart = str(self.root / str(i) / 'maidata.txt')
            name = f'{i}.plan.npz'
            rows.append(dict(self.row, chart=chart, plan_file=name, audio_sha256=f'{i:064x}'))
            labels.append(dict(self.label, chart=chart))
            np.savez_compressed(self.root / name, **dict(self.plan, plan_target=self.plan['plan_target']*i))
        self.write(rows+rows[::-1], labels)
        return [r['plan_file'] for r in rows]

    def test_parallel_reads_keep_index_order_and_skip_only_requested_plans(self):
        names = self.many()
        skip = set(names[1::3])
        with patch('song_plan_data._arrays', wraps=_arrays) as read:
            records = list(songs(self.root, self.audit, skip_plan_files=skip))
        expected = [name for name in names if name not in skip]
        self.assertEqual([r['plan_file'] for r in records], expected)
        self.assertCountEqual([c.args[0].name for c in read.call_args_list], expected)
        for r in records:
            i = names.index(r['plan_file'])
            np.testing.assert_array_equal(r['plan_target'], self.plan['plan_target']*i)

    def test_parallel_validation_error_is_reported_in_input_order(self):
        names = self.many()
        for i in (3, 7):
            np.savez_compressed(self.root / names[i], **dict(self.plan, plan_valid=np.empty((1, 2))))
        stream = songs(self.root, self.audit)
        self.assertEqual([next(stream)['plan_file'] for _ in range(3)], names[:3])
        with self.assertRaisesRegex(ValueError, r'3\.plan\.npz'):
            next(stream)

    def test_early_close_does_not_submit_the_full_catalog(self):
        names = self.many()
        with patch('song_plan_data._arrays', wraps=_arrays) as read:
            stream = songs(self.root, self.audit)
            self.assertEqual(next(stream)['plan_file'], names[0])
            stream.close()
        self.assertLess(read.call_count, len(names))

    def test_reused_plan_still_checks_split_conflict_source_and_removed_annotation(self):
        name = self.row['plan_file']

        def read():
            return list(songs(self.root, self.audit, 'train', skip_plan_files={name}))

        self.write([self.row, dict(self.row, split='test', audio_sha256='A'*64)])
        with self.assertRaisesRegex(ValueError, '同一音频'):
            read()
        self.write([self.row, dict(self.row, audio_frames=351)])
        with self.assertRaisesRegex(ValueError, '冲突'):
            read()
        self.write([dict(self.row, manual_structure=True)])
        with self.assertRaisesRegex(ValueError, '人工段落标注'):
            read()
        self.write([dict(self.row, plan_file='missing.plan.npz')])
        with self.assertRaises(FileNotFoundError):
            list(songs(self.root, self.audit, skip_plan_files='missing.plan.npz'))

    def test_one_example_per_difficulty_not_per_window_or_per_audio(self):
        other = dict(self.row, difficulty=6, plan_file='remaster.plan.npz')
        np.savez_compressed(self.root / other['plan_file'], **self.plan)
        self.write([self.row, other, dict(self.row, start='12'), dict(other, start='12')],
                   [self.label, dict(self.label, status='verified', difficulty=6, constant=14.1)])
        data = list(songs(self.root, self.audit))
        self.assertEqual([(r['difficulty'], r['level']) for r in data], [(2, 5.), (6, 14.1)])
        self.assertIsInstance(data[0]['level'], float)
        self.assertIsInstance(data[0]['difficulty'], int)
        self.assertEqual(data[0]['plan_file'], self.row['plan_file'])
        for key, array in self.plan.items():
            np.testing.assert_array_equal(data[0][key], array)
            self.assertEqual(data[0][key].dtype, array.dtype)

    def test_check_unselected_and_unlabelled_audio_before_first_yield(self):
        for split in ('validation', 'test'):
            with self.subTest(split=split):
                hidden = dict(self.row, split=split, difficulty=5, chart='different.txt',
                              audio_sha256='A' * 64, plan_file='other.plan.npz')
                self.write([self.row, hidden])
                with self.assertRaisesRegex(ValueError, '同一音频'):
                    next(songs(self.root, self.audit, splits=('train',)))

    def test_filter_by_catalog_and_train_weight_only(self):
        for update in (dict(chart_type='standard'), dict(status='invalid'),
                       dict(quality_weight=0.), dict(quality_weight=-.2)):
            with self.subTest(update=update):
                self.write([self.row], [dict(self.label, **update)])
                self.assertEqual(list(songs(self.root, self.audit)), [])
        for split in ('validation', 'test'):
            self.write([dict(self.row, split=split)], [dict(self.label, quality_weight=0.)])
            self.assertEqual(list(songs(self.root, self.audit, 'train')), [])
            self.assertEqual(next(songs(self.root, self.audit, split))['split'], split)

    def test_manual_roles_override_old_plan_and_never_rewrite_it(self):
        sections = {str(Path(self.chart).resolve()).casefold(): dict(segments=[
            dict(start=0, end=2, label='主歌'), dict(start=2, end=4, label='副歌')])}
        self.write([self.row], sections=sections)
        path = self.root / self.row['plan_file']
        before = path.read_bytes()
        item = next(songs(self.root, self.audit))
        self.assertEqual(item['section_roles'].tolist(), [ROLE_INDEX['verse'], ROLE_INDEX['chorus']])
        self.assertEqual(path.read_bytes(), before)
        self.write([dict(self.row, manual_structure=True)])
        with self.assertRaisesRegex(ValueError, '人工段落标注'):
            next(songs(self.root, self.audit))

    def test_invalid_or_conflicting_windows_fail_closed(self):
        for rows in ([dict(self.row, audio_sha256='')], [dict(self.row, split='other')],
                     [dict(self.row, plan_file='../bad.plan.npz')],
                     [self.row, dict(self.row, plan_file='changed.plan.npz')]):
            with self.subTest(rows=rows):
                self.write(rows)
                with self.assertRaises(ValueError):
                    next(songs(self.root, self.audit))

    def test_invalid_plan_arrays_are_not_used_for_training(self):
        self.write([self.row])
        for update in (dict(bar_audio=np.empty((2, 80))), dict(section_roles=np.array([0, -1])),
                       dict(bar_times=np.array([[0., 2.], [4., 1.]])),
                       dict(plan_target=np.full((2, 12), np.nan))):
            with self.subTest(field=next(iter(update))):
                np.savez_compressed(self.root / self.row['plan_file'], **dict(self.plan, **update))
                with self.assertRaises(ValueError):
                    next(songs(self.root, self.audit))


if __name__ == '__main__':
    unittest.main()
