from fractions import Fraction
import unittest

import numpy as np

from audio_when import freeze, select_positions
from chart_schema_v3 import parse_chart
from mct_v4_core import HOP, SR, audio_grid_supported, render_chart
from rhythm_evidence import onset_evidence, onset_times


class RhythmEvidenceTests(unittest.TestCase):
    def test_spectral_transient_survives_even_when_original_onset_is_flat(self):
        features = np.zeros((320, 80), dtype=np.float32)
        features[:220, 77] = .5
        features[70:74, 44:64] = .9
        features[270:274, 44:64] = .9
        evidence = onset_evidence(features, SR / HOP)
        peak = 68 + int(np.argmax(evidence[68:75]))
        self.assertGreater(float(evidence[peak]), .25)
        self.assertLessEqual(abs(peak - 70), 1)
        self.assertEqual(int(np.count_nonzero(evidence[68:75])), 1)
        self.assertTrue(np.all(evidence[268:277] == 0.))
        observed = onset_times(evidence, SR / HOP)
        self.assertTrue(any(abs(t - 70 * HOP / SR) <= 1.5 * HOP / SR for t in observed))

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

    def test_detected_tempo_round_trips_with_exact_locked_times(self):
        bpm = 213.07146549224854
        offset = 0.07737171656443469
        parts = [{'start_seconds': offset, 'end_seconds': offset + 8 * 60 / bpm, 'begin_beat': 0}]
        evidence = np.ones(500, dtype=np.float32)
        quota = {'phrases': [{'role': 'body', 'attacks': 8}]}
        plan = freeze(None, parts, quota, [8], offset, bpm, [], evidence=evidence)
        events = [dict(beat=beat, bpm=bpm, objects=['1']) for beat in parts[0]['when_beats']]
        chart = render_chart(events, bpm, offset, 5, 12)
        self.assertEqual([cell['start'] for cell in parse_chart(chart, 5) if cell['objects']], plan['event_times'])


if __name__ == '__main__':
    unittest.main()
