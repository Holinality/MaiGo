from fractions import Fraction
import unittest

import numpy as np

from audio_when import select_positions
from mct_v4_core import HOP, SR, audio_grid_supported
from rhythm_evidence import onset_evidence, onset_times


class RhythmEvidenceTests(unittest.TestCase):
    def test_spectral_transient_survives_even_when_original_onset_is_flat(self):
        features = np.zeros((320, 80), dtype=np.float32)
        features[:220, 77] = .5
        features[70:74, 44:64] = .9
        features[270:274, 44:64] = .9
        evidence = onset_evidence(features, SR / HOP)
        self.assertGreater(float(evidence[70]), .25)
        self.assertEqual(float(evidence[270]), 0.)
        observed = onset_times(evidence, SR / HOP)
        self.assertTrue(any(abs(t - 70 * HOP / SR) < .05 for t in observed))

    def test_triplet_evidence_can_win_without_creating_forbidden_gaps(self):
        evidence = np.zeros(420, dtype=np.float32)
        for i in range(24):
            frame = round(i / 3 * .5 * SR / HOP)
            evidence[frame] = 1.
        beats = select_positions(evidence, 0., .5, 8., 15, gap_from_previous=Fraction(1, 6))
        self.assertEqual(len(beats), 15)
        self.assertTrue(any(beat.denominator == 3 for beat in beats))
        start = -Fraction(1, 6)
        self.assertTrue(all(audio_grid_supported(b-a) for a,b in zip((start,*beats),beats)))


if __name__ == '__main__':
    unittest.main()
