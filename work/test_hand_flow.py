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

    def test_overlap_soft_cost_does_not_release_an_already_held_hand(self):
        segment=_segment(0.)
        held=contacts(_row(1,0,'3h[2:1]','7h[2:1]'),segment)
        first=contacts(_row(2,'1/4','3','7'),segment)
        second=contacts(_row(3,'1/2','3','7'),segment)
        self.assertAlmostEqual(route_effort(held+first),route_effort(held+first,legacy=True))
        self.assertGreater(route_effort(held+first+second),route_effort(held+first+second,legacy=True)+2.)
        released=contacts(_row(4,'3','3','7'),segment)
        self.assertAlmostEqual(route_effort(held+released),route_effort(held+released,legacy=True))

    def test_delayed_slide_crosses_two_phrases_and_reports_actual_join_contact(self):
        segments=[_segment(t) for t in (0.,4.,8.)]
        slide=_row(1,0,'1-5[8##4:4]')
        middle=_row(2,0,'2')
        early=_row(3,'3/2','1','7')
        late=_row(4,'11/2','1','7')
        flow=HandFlow();legacy=HandFlow(legacy=True)
        path=[slide,middle]
        tail,older=flow.frontier(segments,path,2)
        self.assertEqual(older,1)
        bad=flow.join(tail,2,segments[2],early)
        good=flow.join(tail,2,segments[2],late)
        self.assertGreater(bad,good+.75)
        self.assertEqual(dict(legacy.path_joins(segments,path+[early]))[2],0.)
        report=flow.report(segments,path+[early])
        self.assertEqual(report['joins_with_older_carry'],1)
        self.assertEqual(report['highest_cost_joins'],[
            dict(segment_index=2,start_seconds=8.75,cost=round(bad,6))])

    def test_sequence_uses_long_action_from_before_the_previous_phrase(self):
        first=_row(1,0,'3h[1:4.25]')
        middle=_row(2,0,'7')
        hard=_row(3,0,'3','7')
        easy=_row(4,2,'3','7')
        choices={0.:[(0.,first)],4.:[(0.,middle)],8.:[(0.,hard),(.1,easy)]}
        segments=[_segment(t) for t in (0.,4.,8.)]
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),hand_flow=HandFlow(),
                                 transition_risk=lambda a,b:0.,shortlist=lambda audio,start,end,bpm,**_: (
                                     choices[start],np.zeros(16)))
        selected,_=sequence_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([row['id'] for row in selected],[1,2,4])

    def test_forward_report_matches_beam_frontier_across_rests_and_delayed_contacts(self):
        class RecordingFlow(HandFlow):
            def __init__(self):
                super().__init__()
                self.tails={}

            def join(self,tail,index,segment,row):
                self.tails[index]=tail
                return super().join(tail,index,segment,row)

        segments=[_segment(t) for t in (0.,4.,8.,12.,16.,20.,24.)]
        segments[3]['end_seconds']=21.  # A smaller subsequent upper bound must still filter the heap.
        segments[4]['source_events']=[dict(start='33/2',bpm=240)]
        rows=[_row(1,0,'1-5[12##4:4]','8h[1:10]','2-6[21##4:2]'), _row(2,0,'2-6[8##4:4]'), None,
              _row(3,0,'1','7'), _row(4,0,'3','7'), None, _row(5,0,'8','4')]
        flow=RecordingFlow();beam=HandFlow()
        scores=list(flow._path_scores(segments,rows))
        for index,cost,older in scores:
            tail,expected_older=beam.frontier(segments,rows,index)
            self.assertEqual(flow.tails[index],tail)
            self.assertEqual(older,expected_older)
            self.assertEqual(cost,beam.join(tail,index,segments[index],rows[index]))
        self.assertEqual([index for index,_,_ in scores],[1,3,4,6])
        self.assertEqual(dict((index,older) for index,_,older in scores)[3],3)
        self.assertIn(21.,{contact.begin for contact in flow.tails[3]})
        self.assertNotIn(21.,{contact.begin for contact in flow.tails[4]})

    def test_replacement_scores_a_long_action_before_the_previous_phrase(self):
        segments=[_segment(t) for t in (0.,4.,8.)]
        flow=HandFlow()
        first=_row(1,0,'1-5[8##4:4]')
        middle=_row(2,0,'2')
        early=_row(3,'3/2','1','7')
        late=_row(4,'11/2','1','7')
        self.assertLess(flow.replacement_cost(segments,[first,middle,early],2,late),-2.)

    def test_high_fit_only_soft_ranks_profile_equivalents_after_native_prefix_check(self):
        from unittest.mock import Mock
        from generate_mct_v4 import repair_high_fit_profile
        from mct_v4_core import metrics

        rows=[_row(1,0,'2'),_row(2,0,'3'),_row(3,0,'1'),
              _row(4,0,'1-5[4:1]'),_row(5,0,'3-7[4:1]'),_row(6,0,'4-8[4:1]')]
        for row in rows:row['stats']=metrics(row['events'],8)
        path=rows[:3]
        segments=[_segment(t) for t in (0.,4.,8.)]
        segments[-1]['cells']=[dict(end_beat='24')]
        lower=np.zeros(16);lower[2]=.66
        hand_flow=Mock()
        hand_flow.replacement_cost.side_effect=lambda segments,path,index,row: -row['id']
        composer=SimpleNamespace(chart_type='dx',band=dict(q05=lower,q95=np.ones(16)),hand_flow=hand_flow)
        checker=Mock();checker.check_many.return_value=[dict(passed=True),dict(passed=True),dict(passed=False)]
        harness=SimpleNamespace(initial_slide_budget=0,checker=checker,frontier=lambda path:12.,
                                render=lambda path:str(path[-1]['id']),quality=lambda *args:dict(passed=True),
                                check_finalist=Mock(return_value=dict(passed=True)))
        chosen=repair_high_fit_profile(harness,[(0.,path,None,None)],
                                       {2:([(score,row) for score,row in enumerate(rows[3:])],None)},
                                       segments,composer,[None]*3)
        self.assertEqual(chosen[-1]['id'],5)
        self.assertEqual([call.args[-1]['id'] for call in hand_flow.replacement_cost.call_args_list],[4,5])
        self.assertEqual(harness.check_finalist.call_args.args[0],'5')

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
