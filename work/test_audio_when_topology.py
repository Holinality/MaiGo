"""Preserve acoustic scoring while sharing exporter-legality work."""
from fractions import Fraction
import unittest

import numpy as np
import audio_when


class PositionTopologyTests(unittest.TestCase):
    def setUp(self):
        audio_when._position_links.cache_clear()
        self.onset = np.random.default_rng(2411).uniform(0, 1, 1800)
        self.quiet = np.arange(1800) % 11 < 3

    def test_previous_solver_fixtures_preserve_exact_times(self):
        cases = [
            ((0., .4, 8., 8, False, None),
             ('1/4', '5/4', '7/4', '2', '19/4', '21/4', '6', '13/2')),
            ((0., .6, 8., 12, True, None),
             ('3/4', '1', '4/3', '7/2', '4', '21/4', '11/2', '25/4', '13/2', '20/3', '15/2', '31/4')),
            ((-.15, .3, 4.7, 9, False, Fraction(1, 3)),
             ('5/6', '7/6', '3/2', '7/4', '5/2', '11/4', '3', '23/6', '14/3')),
            ((.42, .5, 6., 7, True, Fraction(1, 4)),
             ('0', '1/2', '5/3', '23/6', '13/3', '9/2', '11/2')),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                result = audio_when.select_positions(self.onset, *args[:5],
                    gap_from_previous=args[5], quiet=self.quiet)
                self.assertEqual(tuple(map(str, result)), expected)

    def test_rise_times_and_requested_counts_share_one_legal_topology(self):
        audio_when.select_positions(self.onset, 0., .4, 8., 8)
        first = audio_when._position_links.cache_info()
        self.assertEqual((first.misses, first.hits), (1, 0))
        audio_when.select_positions(self.onset, 0., .4, 8., 12)
        second = audio_when._position_links.cache_info()
        self.assertEqual((second.misses, second.hits), (1, 1))

    def test_reused_topology_does_not_reuse_acoustic_scores(self):
        first = audio_when.select_positions(self.onset, 0., .4, 8., 8, quiet=self.quiet)
        # Same grid but different evidence must still change the selected times.
        second = audio_when.select_positions(self.onset[::-1].copy(), 0., .4, 8., 8, quiet=self.quiet)
        self.assertNotEqual(first, second)
        self.assertEqual(audio_when._position_links.cache_info().misses, 1)


if __name__ == '__main__':
    unittest.main()
