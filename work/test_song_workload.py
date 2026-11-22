import unittest

import numpy as np
from song_workload import allocate, ranks, coverage_mask


class BudgetTests(unittest.TestCase):
    def test_fractional_budgets_preserve_total_and_silent_tail(self):
        values = allocate([.6,.6,.6,.2,0],4)
        self.assertEqual(values.tolist(),[1,1,1,1,0])
        self.assertEqual(allocate([0,0],0).tolist(),[0,0])

    def test_constant_music_has_no_artificial_peak_from_tie_order(self):
        np.testing.assert_array_equal(ranks(np.ones(8),np.ones(8,dtype=bool)),[.5]*8)

    def test_bridge_with_continuing_attacks_cannot_select_only_the_last_note(self):
        pulse=tuple(i/2 for i in range(16))
        required=coverage_mask(pulse,3)
        self.assertEqual(required,15)
        self.assertNotEqual(coverage_mask([7.5],1)&required,required)
        self.assertEqual(coverage_mask([0,2,4,6],1)&required,required)
        self.assertEqual(coverage_mask((),3),0)
