"""CPU clock fixtures for worker progress. No model or CUDA required."""
from pathlib import Path
import unittest
from unittest.mock import patch

from v3_worker import BatchProgress, Reporter


class ProgressClockTests(unittest.TestCase):
    def test_first_last_and_timed_reports_include_unreported_batches(self):
        # The first resumed batch includes 40 s of worker startup. The next
        # two measured batches take .125 and .375 s around a 12 s pause.
        with patch('v3_worker.time.perf_counter', side_effect=[0., 40., 40.125, 52.5, 52.55]):
            meter = BatchProgress(paused=3.)
            first = meter.advance(101, 104, 3., tokens=80)
            self.assertIsNone(first['eta_seconds'])
            self.assertIsNone(meter.advance(102, 104, 3., tokens=10))
            middle = meter.advance(103, 104, 15., tokens=90)
            self.assertEqual(middle['tokens_per_second'], 200.)
            self.assertEqual(middle['step_seconds'], .375)
            self.assertEqual(middle['eta_seconds'], .25)
            self.assertEqual(meter.advance(104, 104, 15.)['eta_seconds'], 0.)

    def test_last_twenty_batches_only_and_validation_starts_fresh(self):
        with patch('v3_worker.time.perf_counter', side_effect=range(30)):
            meter = BatchProgress(0)
            meter.advance(1, 50, 0)
            meter.advance(2, 50, 0, tokens=1000)
            for index in range(3, 23):
                sample = meter.advance(index, 50, 0, tokens=10)
            self.assertEqual(sample['tokens_per_second'], 10.)
            self.assertEqual(sample['eta_seconds'], 28.)
            validation = BatchProgress(0)
            self.assertIsNone(validation.advance(1, 5, 0)['eta_seconds'])
            self.assertEqual(validation.advance(2, 5, 0)['eta_seconds'], 3.)

    def test_one_batch_never_has_a_positive_remaining_estimate(self):
        with patch('v3_worker.time.perf_counter', side_effect=[0., 5.]):
            timer = BatchProgress(0)
            self.assertEqual(timer.advance(1, 1, 0)['eta_seconds'], 0.)

    def test_paused_heartbeat_keeps_elapsed_frozen(self):
        rows = []
        now = [100.]
        def sleep(_):
            now[0] += 5.
        with (patch('v3_worker.time.time', side_effect=lambda: now[0]),
              patch('v3_worker.time.sleep', side_effect=sleep),
              patch.object(Path, 'read_text', side_effect=['{"action":"pause"}'] * 2 + ['{"action":"run"}']),
              patch('v3_worker.atomic', side_effect=lambda _path, data: rows.append(data.copy()))):
            report = Reporter(Path('.'))
            now[0] = 108.
            report.control()
            now[0] = 120.
            report.update(batch=5)
        self.assertEqual([row['updated'] for row in rows], [108., 113., 118., 120.])
        self.assertEqual([row['elapsed_seconds'] for row in rows], [8., 8., 8., 10.])
        self.assertEqual(report.paused, 10.)


if __name__ == '__main__':
    unittest.main()
