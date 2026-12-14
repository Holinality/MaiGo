import unittest
import numpy as np

from tempo_probe import HOP, SR, propose


class TempoProbeTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((round(SR / HOP * 16), 80))
        self.sections = [dict(label='inst', start_seconds=t) for t in range(1, 15, 2)]
        self.timing = dict(bpm=118.5, candidates=[dict(bpm=118.5)],
                           source='global_onset_periodicity', needs_beat_review=True)

    def test_keeps_original_without_independent_evidence(self):
        for sections in (self.sections, [], self.sections[:2] * 4):
            out = propose(self.audio, sections, self.timing)
            self.assertFalse(out['proposed'])
            self.assertEqual(out['bpm'], 118.5)

    def test_harmonics_and_structure_recover_integer_pulse(self):
        frames = np.round(np.arange(0, 16, .5) * SR / HOP).astype(int)
        for index in frames:
            self.audio[index:index + 2, :77] = 1.
        out = propose(self.audio, self.sections, self.timing)
        self.assertTrue(out['proposed'])
        self.assertEqual(out['bpm'], 120.)
        self.assertEqual(self.timing['bpm'], 118.5)
        manual = dict(self.timing, source='manual')
        self.assertFalse(propose(self.audio, self.sections, manual)['proposed'])
