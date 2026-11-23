"""Guard hold occupation, real Fit clocks and ranking across phrase seams."""
import unittest
from types import SimpleNamespace

import numpy as np

from generate_mct_v4 import sequence_plan
from hand_flow import HandFlow, contacts, route_effort


def _row(identifier, beat, *tokens):
    return dict(id=identifier, motif=str(identifier), song='test',
                events=[dict(beat=str(beat), bpm=120, objects=list(tokens))],
                y=np.zeros(16), stats=dict(attacks=1, objects=len(tokens)))


def _segment(start):
    return dict(start_seconds=start, end_seconds=start+4., bpm=120, begin_beat=int(start*2))


class HandFlowTests(unittest.TestCase):
    def test_held_hand_keeps_available_hand_limit_at_the_boundary(self):
        left, right = _segment(0.), _segment(4.)
        hold, chord = _row(1, 7, '8h[2:1]'), _row(2, 0, '1', '8')
        released = _row(3, 7, '8')
        flow = HandFlow()
        with_hold = flow.seam(0, left, hold, 1, right, chord)
        with_release = flow.seam(0, left, released, 1, right, chord)
        self.assertGreater(with_hold, with_release + 0.75)
        self.assertEqual(flow.seam(0, left, hold, 2, _segment(8.), chord), 0.)

    def test_fit_uses_destination_bpm_and_delayed_slide_tail(self):
        row = _row(1, 0, '1-5[4:1]')
        absolute = contacts(row, {**_segment(0.), 'source_events': [{'start': '1/8', 'bpm': 240}]})
        self.assertEqual([(c.begin, c.release, c.start, c.end) for c in absolute],
                         [(0.125, 0.125, '1', '1'), (0.375, 0.625, 'A1', 'A5')])

    def test_busy_right_hand_increases_reach_cost(self):
        left = _segment(0.)
        hold = _row(1, 0, '3h[1:1]', '7')
        easy = _row(2, 0.125, '7')
        cross = _row(3, 0.125, '3')
        held = contacts(hold, left)
        self.assertGreater(route_effort(held + contacts(cross, left)),
                           route_effort(held + contacts(easy, left)) + .5)

    def test_search_prefers_join_over_cheaper_isolated_collision(self):
        first = _row(1, 7, '8h[2:1]')
        hard = _row(2, 0, '1', '8')
        easy = _row(3, 0, '1')
        # A free hand can take either single, but neither two-input chord is
        # available during the Hold. Offer a separated complete join.
        easy['events'] = [dict(beat='0', bpm=120, objects=['1']),
                          dict(beat='1', bpm=120, objects=['8'])]
        composer = SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),
                                   transition_risk=lambda a,b:0.,hand_flow=HandFlow(),
                                   shortlist=lambda audio,start,end,bpm,**_: (
                                       [(0.,first)] if start==0. else [(0.,hard),(.2,easy)], np.zeros(16)))
        selected,_ = sequence_plan(composer,np.zeros((10,80)),[_segment(0.),_segment(4.)],{},1)
        self.assertEqual([row['id'] for row in selected], [1,3])
        self.assertIn('mean_join_cost',composer.hand_flow.report([_segment(0.),_segment(4.)],selected))


if __name__ == '__main__':
    unittest.main()
