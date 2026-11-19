import unittest

import numpy as np
from chart_geometry_v4 import transform_row
from generate_mct_v4 import select_diverse_candidates
from mct_v4_core import metrics, render_chart, risk_features
from when_what_where import describe, geometry_key, intent_sequence, staged_choices


class StagedPlanningTests(unittest.TestCase):
    def test_zero_duration_outer_hold_behaves_as_tap_and_keeps_notation(self):
        fake = self.row(1,[0,1],[['4bh[1:0]'],['2h[4:1]']])['events']
        tap = self.row(1,[0,1],[['4b'],['2h[4:1]']])['events']
        self.assertEqual(intent_sequence(fake),intent_sequence(tap))
        self.assertEqual(metrics(fake,8),metrics(tap,8))
        self.assertEqual(metrics(fake,8)['holds'],1)
        np.testing.assert_array_equal(risk_features(fake,8),risk_features(tap,8))
        self.assertIn('4bh[4:0]',render_chart(fake,150,0,5,13.8))

    def row(self, index, beats, chords):
        events = [dict(beat=str(beat), bpm=150, objects=objects)
                  for beat, objects in zip(beats,chords)]
        stats = metrics(events,8)
        return dict(id=index,song=str(index),motif=str(index),events=events,
                    stats=stats,y=np.array(stats['vector']))

    def test_structure_diversity_ignores_global_d8_and_scoring_flags(self):
        base = self.row(1,[0,1],[['1b','B2'],['3-7[4:1]*-1[8:1]']])
        moved = transform_row(base,3,True)
        self.assertEqual(geometry_key(base['events']),geometry_key(moved['events']))
        self.assertEqual(intent_sequence(base['events']),intent_sequence(moved['events']))
        other = self.row(2,[0,1],[['1b','B2'],['4-7[4:1]*-1[8:1]']])
        self.assertNotEqual(geometry_key(base['events']),geometry_key(other['events']))
        one_track = self.row(3,[0,1],[['1b','B2'],['3-7[4:1]']])
        self.assertNotEqual(intent_sequence(base['events']),intent_sequence(one_track['events']))

    def test_seed_changes_choices_without_mutating_donors(self):
        rows = [self.row(i,[0,i%3+1],[['1'],[str(i%7+2)]]) for i in range(15)]
        def choose(seed):
            choices=staged_choices([(0.,r) for r in rows],rows[0]['y'],np.ones(16),
                lambda r:0.,None,seed,0.,4,[],select_diverse_candidates)
            for _,r in choices:
                self.assertIs(r['events'],rows[r['id']]['events'])
            return [r['id'] for _,r in choices]
        self.assertEqual(choose(101),choose(101))
        self.assertGreater(len({tuple(choose(seed)) for seed in range(8)}),1)

    def test_fit_receipt_uses_source_grid_and_donor_intent(self):
        row=self.row(1,[0,2],[['2'],['3h[4:1]']])
        segment=dict(begin_beat=8,source_events=[dict(beat='25/3'),dict(beat='9')])
        receipt=describe([row],[segment])[0]
        self.assertEqual(receipt['when'],['1/3','1'])
        self.assertEqual(receipt['what'],intent_sequence(row['events']))
