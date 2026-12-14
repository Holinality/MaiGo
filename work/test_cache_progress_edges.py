"""CPU-only fixtures for cache boundaries, trailing rests and paused controls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from chart_schema_v3 import parse_chart
from mct_v4_view import view
from train_syntax_v3 import _empty_chart_tail, build_cache
from v3_worker import Reporter, StopJob, atomic


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


class CacheBoundaryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.source, self.cache = root / 'songs', root / 'cache'
        self.events = []

    def song(self, name, text, with_audio=True):
        folder = self.source / name
        folder.mkdir(parents=True)
        (folder / 'maidata.txt').write_text(text, encoding='utf-8')
        if with_audio:
            (folder / 'track.mp3').write_bytes(b'fixture')

    def build(self, control=None, frames=160):
        # 160 native frames cover 1.86 s, just short of the next 2 s window.
        with patch('train_syntax_v3.extract_audio', return_value=np.ones((frames, 80), np.float32)):
            return build_cache(self.source, self.cache, window_seconds=2, semantic_structure=False,
                               progress=self.events.append, control=control)

    def test_only_empty_trailing_rests_wholly_past_audio_are_reclassified(self):
        self.song('mixed', '\n'.join([
            '&inote_2=(120){4}1,2,3,4,,,,,E',           # empty tail
            '&inote_3=(120){4}1$,2,E',                 # excluded syntax
            '&inote_4=(120){4}1,2,3,4,5,,,6,E',        # out-of-bounds attacks
            '&inote_5=(120){4}1,2,3,4,,,,,5,6,7,8,E',  # gap before out-of-bounds attacks
            '&first_6=-2', '&inote_6=(120){4},,,,1,2,3,4,E',  # before the start
            '&inote_7=(120){4}1h[4:8],2,3,4,,,,,E',    # tail crossed by a hold
        ]))
        summary = self.build()
        self.assertEqual(summary['skipped_empty_tail'], 1)
        self.assertEqual(summary['windows'], 5)
        self.assertEqual(read(self.cache / 'issue_summary.json'),
                         dict(errors=5, excluded=1, skipped_empty_tail=1))
        failures = read(self.cache / 'failures.json')
        self.assertEqual([r['difficulty'] for r in failures if r['category'] == 'error'], [4, 5, 5, 6, 7])
        issues = [json.loads(line) for line in (self.cache / 'issues.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['difficulty'] for r in issues if r['category'] == 'skipped_empty_tail'], [2])
        self.assertEqual(self.events[-1]['skipped_empty_tail'], 1)
        metrics = view(self.events[-1], {})['metrics']
        self.assertEqual({r['label']: r['value'] for r in metrics}['跳过曲尾空窗'], '1')

    def test_rest_still_partly_in_audio_is_kept(self):
        self.song('partial', '&inote_5=(120){4}1,2,3,4,,,,,E')
        result = self.build(frames=200)
        self.assertEqual(result['windows'], 2)
        self.assertEqual(result['skipped_empty_tail'], 0)
        self.assertEqual(read(self.cache / 'failures.json'), [])

    def test_prior_actions_must_have_finished(self):
        for note, empty in [('1-5[4:8]', False), ('Ch[4:6]', False), ('2h[4:4]', True)]:
            with self.subTest(note=note):
                cells = parse_chart('&inote_5=(120){4}' + note + ',2,3,4,,,,,E', 5)
                self.assertIs(_empty_chart_tail(cells, '2'), empty)

    def test_pause_boundary_sees_finished_and_skipped_songs(self):
        self.song('01', '&inote_5=(120){4}1,2,3,4,,,,,E')
        self.song('02', '&inote_5=(120){4}1,2,E', with_audio=False)
        self.song('03', '&inote_5=(120){4}1$,E')
        at_control = []
        def control():
            row = self.events[-1]
            at_control.append((row['batch'], row['samples'], row['failures'], row['skipped_empty_tail']))
        self.build(control)
        self.assertEqual(at_control, [(0, 0, 0, 0), (1, 1, 0, 1), (2, 1, 1, 1)])
        final = self.events[-1]
        self.assertEqual((final['batch'], final['batches'], final['excluded']), (3, 3, 1))


class PauseControlTests(unittest.TestCase):
    def test_confirmed_pause_survives_invalid_reads_until_explicit_run(self):
        actions = ['{"action":"pause"}', PermissionError('locked'), FileNotFoundError(), '{', 'null',
                   '{}', '{"action":"unknown"}', '{"action":"run"}']
        states = []
        with (patch.object(Path, 'read_text', side_effect=actions),
              patch('v3_worker.time.sleep'),
              patch('v3_worker.atomic', side_effect=lambda _, data: states.append(data['state']))):
            Reporter(Path('.')).control()
        self.assertEqual(states, ['paused'] * (len(actions) - 1) + ['running'])

    def test_stop_after_transient_error_does_not_resume(self):
        states = []
        with (patch.object(Path, 'read_text', side_effect=['{"action":"pause"}', OSError(), '{"action":"stop"}']),
              patch('v3_worker.time.sleep'),
              patch('v3_worker.atomic', side_effect=lambda _, data: states.append(data['state']))):
            with self.assertRaises(StopJob):
                Reporter(Path('.')).control()
        self.assertEqual(states, ['paused', 'paused'])

    def test_atomic_control_changes_at_pause_and_normal_boundaries(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            reporter = Reporter(root)
            control = root / 'control.json'
            reporter.control()  # a new job has no control file
            atomic(control, {'action': 'pause'})
            actions = iter(['pause', 'run'])
            def tick(_):
                self.assertEqual(read(root / 'progress.json')['state'], 'paused')
                atomic(control, {'action': next(actions)})
            with patch('v3_worker.time.sleep', side_effect=tick):
                reporter.control()
            self.assertEqual(read(root / 'progress.json')['state'], 'running')
            reporter.control()
            atomic(control, {'action': 'stop'})
            with self.assertRaises(StopJob):
                reporter.control()


if __name__ == '__main__':
    unittest.main()
