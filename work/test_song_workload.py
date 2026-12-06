import unittest

import numpy as np

from song_workload import allocate_extras


class ExtraAllocationTests(unittest.TestCase):
    def test_busy_singles_do_not_receive_the_same_chord_rate_as_chord_passages(self):
        attacks = np.array([24, 12, 0])
        raw = np.log1p([[3, 3.2], [1.5, 2.5], [0, 0]])
        pool = np.log1p([[1, 1.2], [2, 2.6], [3, 4.5], [2, 3]])
        extras = allocate_extras(attacks, raw, pool, 12)
        self.assertEqual(int(extras.sum()), 12)
        self.assertEqual(extras[2], 0)
        self.assertGreater(extras[1] / attacks[1], extras[0] / attacks[0])

    def test_rare_chords_remain_assignable_in_a_tap_heavy_pool(self):
        attacks = np.array([10, 0, 10])
        raw = np.log1p([[1, 1], [0, 0], [1, 1]])
        extras = allocate_extras(attacks, raw, np.log1p([[1, 1], [2, 2]]), 2)
        self.assertEqual(extras.tolist(), [1, 0, 1])


if __name__ == '__main__':
    unittest.main()
