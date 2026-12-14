import unittest

import numpy as np

from song_workload import allocate_extras, density_budget


class ExtraAllocationTests(unittest.TestCase):
    def test_budget_protects_short_songs_before_freezing_anchors(self):
        band=dict(q05=[.5909011062850456,.7396893727601634],
                  q95=[.9058066080208388,1.1020142947764682])
        self.assertEqual(density_budget(17,0,band,25),21)
        self.assertEqual(density_budget(21,1,band,25),29)
        self.assertEqual(density_budget(28,0,band,25),28)
        self.assertEqual(density_budget(100,0,band,25),36)
        self.assertEqual(density_budget(17,0,None,25),17)

    def test_locked_reselection_preserves_clock_and_screens_each_candidate(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        from generate_mct_v4 import repair_high_fit_profile
        from mct_v4_core import metrics
        def row(i,tokens):
            events=[dict(beat=str(b),bpm=120,objects=notes) for b,notes in enumerate(tokens)]
            return dict(id=i,events=events,stats=metrics(events,8))
        old=row(1,[['1'],['2'],['3'],['4']])
        bad=row(2,[['1','8'],['2'],['3'],['4']])
        good=row(3,[['1','5'],['2'],['3'],['4']])
        low=np.zeros(16)
        low[5]=.2
        composer=SimpleNamespace(chart_type='dx',band=dict(q05=low,q95=np.ones(16)))
        checker=Mock()
        checker.check_many.return_value=[dict(passed=False),dict(passed=True)]
        harness=SimpleNamespace(initial_slide_budget=0,checker=checker,frontier=lambda path:4.,
            render=lambda path:str(path[0]['id']),quality=lambda *a:dict(passed=True),
            check_finalist=Mock(return_value=dict(passed=True)))
        path=[old,None]
        result=repair_high_fit_profile(harness,[(0.,path,None,None)],{0:([(1.,bad),(2.,good)],None)},
            [dict(when_beats=('0','1','2','3')),dict(silence=True)],composer,[None,None],duration=8.)
        self.assertEqual(result,[good,None])
        self.assertEqual(path,[old,None])
        self.assertEqual([e['beat'] for e in result[0]['events']],['0','1','2','3'])
        harness.check_finalist.assert_called_once_with('3',result,reuse_verified=False)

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
