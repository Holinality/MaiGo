"""CPU equivalence and lifetime checks for the opt-in dual-stream reader."""
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from chart_geometry_v4 import GEOMETRY_POLICY
from chart_schema_v3 import encode
from context_dataset_v4 import MERTContextDataset, mert_collate
from reference_context_v4 import REFERENCE_POLICY
from test_mert_cache_audit import make_cache
from train_syntax_v3 import _open_audio_map
from training_schedule import CAUSAL_SUFFIX_POLICY


class FastAudioReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.cache, self.audit = root / 'cache', root / 'audit.json'
        make_cache(self.cache, root)
        index = self.cache / 'index.jsonl'
        rows = [json.loads(line) for line in index.read_text(encoding='utf-8').splitlines()]
        labels = []
        for i, row in enumerate(rows):
            row.update(bpm=120., chart=str(root / str(i) / 'maidata.txt'), split='train')
            labels.append(dict(chart=row['chart'], difficulty=5, constant=13.5,
                               status='weak', chart_type='dx'))
            for key in ('audio_file', 'mert_file', 'mert_global_file'):
                path = self.cache / row[key]
                shape = np.load(path, allow_pickle=False).shape
                np.save(path, np.full(shape, 1 + i, dtype=np.float16))
        rows.append(dict(rows[0], start='1', end='2', tokens=encode('(120){4}2,6,E')))
        index.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        self.audit.write_text(json.dumps(dict(charts=labels)), encoding='utf-8')

    def dataset(self, fast):
        data = MERTContextDataset(self.cache, 'train', self.audit, reference_policy=REFERENCE_POLICY,
                                  geometry_policy=GEOMETRY_POLICY, causal_prefix_policy=CAUSAL_SUFFIX_POLICY)
        if fast:
            data.fast_io = True
        return data

    def same_batch(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            if isinstance(left[key], dict):
                self.same_batch(left[key], right[key])
            else:
                self.assertEqual(left[key].dtype, right[key].dtype, key)
                self.assertTrue(torch.equal(left[key], right[key]), key)

    def test_augmentation_reference_and_padding_match_classic(self):
        classic, fast = self.dataset(False), self.dataset(True)
        self.assertFalse(classic.fast_io)
        self.assertIsNotNone(fast.reference(fast.records[0]))
        for epoch in (1, 2, 3, 7):
            classic.epoch = fast.epoch = epoch
            self.same_batch(mert_collate([classic[i] for i in (2, 0, 1)]),
                            mert_collate([fast[i] for i in (2, 0, 1)]))
        self.assertFalse(classic._maps)

    def test_only_two_local_opens_for_repeated_song_and_independent_outputs(self):
        data = self.dataset(True)
        with patch('train_syntax_v3._open_audio_map', wraps=_open_audio_map) as opened:
            item = data[0]
            expected = data[0]
            for key in ('plan_target', 'bar_audio', 'audio', 'global_audio', 'mert_bar_audio'):
                item[key][:] = 7
            for key in ('mert_audio', 'global_mert'):
                self.assertFalse(item[key].flags.writeable)
            self.same_batch(mert_collate([expected]), mert_collate([data[0]]))
            self.assertEqual(opened.call_count, 2)

    def test_eviction_preserves_inflight_views_and_spawn_drops_open_maps(self):
        data = self.dataset(True)
        data._MAP_LIMIT = 1
        data._GLOBAL_LIMIT = 65536
        a, b = data[0], data[1]
        self.assertEqual(len(data._maps), 1)
        self.assertLessEqual(data._global_bytes, data._GLOBAL_LIMIT)
        for key in ('global_mert', 'mert_audio'):
            self.assertTrue((a[key] == 1).all())
            self.assertTrue((b[key] == 2).all())
        worker = pickle.loads(pickle.dumps(data))
        self.assertTrue(worker.fast_io)
        self.assertFalse(worker._maps or worker._globals or worker._plans)
        self.assertEqual((worker._global_bytes, worker._plan_bytes), (0, 0))
        self.same_batch(mert_collate([a]), mert_collate([worker[0]]))

    def test_standard_numpy_formats_and_object_rejection(self):
        values = np.asfortranarray(np.arange(42, dtype=np.float32).reshape(6, 7))
        for version in ((1, 0), (2, 0), (3, 0)):
            path = self.cache / f'test-{version[0]}.npy'
            with path.open('wb') as f:
                np.lib.format.write_array(f, values, version=version)
            mapped = _open_audio_map(path)
            self.assertFalse(mapped.flags.writeable)
            np.testing.assert_array_equal(mapped, values)
        bad = self.cache / 'object.npy'
        np.save(bad, np.array([[None]], dtype=object))
        with self.assertRaises(ValueError):
            _open_audio_map(bad)


if __name__ == '__main__':
    unittest.main()
