"""Regressions for timing, placement, and teacher-forced training."""
from fractions import Fraction as F
import unittest
import torch
import numpy as np

from chart_geometry_v4 import augment_item, transform_text
from chart_schema_v3 import ALPHABET, VOCAB_SIZE, encode, parse_chart
from context_dataset_v4 import collate
from context_training_loss import context_loss, tempo_hand_loss
from context_objective_version import HAND_REACH_OBJECTIVE
from tempo_playability import TempoGuard, alternating_sweeps, report
from training_hand_flow import annotate_reach_pairs


def cells(body):
    return parse_chart('&first=0.02\n&inote_5='+body+',E\n',5)


def row(keys):
    return dict(id=keys,events=[dict(beat=str(F(i,4)),objects=k.split('/'),bpm=120)
                                for i,k in enumerate(keys.split())])


def example(text, start='0', end='1'):
    return dict(text=text,chart='fixture',difficulty=5,start=start,end=end,level=13.5)


class TempoChecks(unittest.TestCase):
    def test_rapid_join_only_demotes_severe_reaches_across_a_fast_boundary(self):
        def penalty(gap, effort):
            segments = [dict(start_seconds=t,source_events=[dict(start=str(t))]) for t in (0,gap)]
            return TempoGuard(segments,13.5).rapid_join_penalty(1,effort)
        self.assertEqual(penalty(.08,.8),0.)
        self.assertEqual(penalty(.16,2.),0.)
        self.assertGreater(penalty(.08,2.),penalty(.08,1.5))
        self.assertGreater(penalty(.08,1.5),0.)

    def test_fit_fast_taps_preserve_clock_lane_counts_and_protected_objects(self):
        from tempo_playability import alternating_taps
        import copy
        taps = row('1h[4:1] 5 6 5 8 7 8 5 3 4 2x 1/3 B2 1-5[4:1]')['events']
        before = copy.deepcopy(taps)
        times = [i*60/188/4 for i in range(len(taps))]
        options = list(alternating_taps(taps,times,.1))
        self.assertTrue(options)
        self.assertEqual(taps,before)
        for revised,start,order in options:
            self.assertEqual(start,1)
            self.assertCountEqual(order,'565878534')
            self.assertEqual(revised[:1],taps[:1])
            self.assertEqual(revised[10:],taps[10:])
            self.assertEqual([e['beat'] for e in revised],[e['beat'] for e in taps])
            self.assertTrue(all(a!=b for a,b in zip(order,order[1:])))
        self.assertFalse(list(alternating_taps(taps,[i*.2 for i in range(len(taps))],.1)))

    def test_fit_search_only_adds_faster_clock_variants_when_hand_cost_falls(self):
        from hand_flow import HandFlow
        from types import SimpleNamespace
        taps = dict(row('5 6 5 8 7 8 5 3 4'),beats=8)
        seg = dict(start_seconds=0.,end_seconds=8*60/188,bpm=188,
                   source_events=[dict(start=str(F(i*15,188)),bpm=188) for i in range(9)])
        guard = TempoGuard([seg],13.5)
        flow = HandFlow(performance=True)
        composer = SimpleNamespace(hand_flow=flow,risk_weight=0.,strain_limits=np.full(2,1000.))
        original = [(1.,taps)]
        options = guard.tap_choices(0,original,composer,set())
        self.assertGreater(len(options),1)
        self.assertIs(options[0][1],taps)
        for _,variant in options[1:]:
            self.assertLess(flow.selection_cost(0,seg,variant),flow.selection_cost(0,seg,taps)-1.)
            self.assertTrue(guard.fits(0,variant,188))
            self.assertEqual(variant['source_id'],taps['id'])
        for protected in ('abac_style','touch_sweep','donor_blocks'):
            self.assertEqual(len(guard.tap_choices(0,[(1.,dict(taps,**{protected:True}))],composer,set())),1)

    def test_cleaner_burst_cannot_hide_a_forced_reach_after_hold(self):
        from hand_flow import HandFlow
        from types import SimpleNamespace
        taps = dict(row('2/6h[4:1] 8x 8 7 7 1x 2/8 3/7 5 4 5 3 4 3 6 6 3 4 5'),beats=8)
        grid = [0,2,4,6,8,10,12,14,18,19,20,22,23,24,26,27,28,29,30]
        seg = dict(start_seconds=0.,end_seconds=8*60/188,bpm=188,
                   source_events=[dict(start=str(F(i*15,188)),bpm=188) for i in grid])
        guard = TempoGuard([seg],13.5)
        flow = HandFlow(performance=True)
        composer = SimpleNamespace(hand_flow=flow,risk_weight=0.,strain_limits=np.full(2,1000.))
        original = [(1.,taps)]
        # The last burst has easier routes but all retain a rushed jump from
        # 2 to 8 at the beginning while the other hand is holding 6.
        self.assertGreater(flow.selection_cost(0,seg,taps),10.)
        self.assertEqual(guard.tap_choices(0,original,composer,set()),original)

    def test_touch_arcs_preserve_each_hand_and_event_times(self):
        events=row('D4 D3 D2 D1 D5 D6 D7 D8')['events']
        times=[.08*i for i in range(8)]
        original=[e['objects'][0] for e in events]
        choices=list(alternating_sweeps(events,times,.10))
        self.assertEqual(len(choices),2)
        for updates,_,order in choices:
            self.assertEqual([e['beat'] for e in updates],[e['beat'] for e in events])
            self.assertCountEqual(order,original)
            self.assertCountEqual([order[::2],order[1::2]],[original[:4],original[4:]])
        self.assertEqual([e['objects'][0] for e in events],original)
        self.assertFalse(list(alternating_sweeps(events,[.16*i for i in range(8)],.1)))
        events[4]['objects']=['D5f']
        self.assertFalse(list(alternating_sweeps(events,times,.10)))

    def test_tempo_and_division_share_a_real_clock(self):
        for bpm,division,unsafe in ((188,16,True),(188,8,False),(94,16,False),(94,32,True)):
            body=f'({bpm}){{{division}}}1,1/7,7'
            result=report(cells(body),13.5)
            self.assertEqual(len(result['conflicts']),2 if unsafe else 0)
            guard=TempoGuard([dict(start_seconds=0,bpm=bpm)],13.5)
            if division==16:
                self.assertEqual(guard.fits(0,row('1 1/7 7'),bpm),not unsafe)
        self.assertFalse(report(cells('(188){16}4,5,4,5,4,5,4'),13.5)['conflicts'])
        self.assertEqual(report(cells('(188){16}4,4x'),13.5)['conflicts'][0]['reason'],'rapid_repeat')

    def test_real_bpm_change_and_fast_chord_in_either_direction(self):
        chart=cells('(94){16}1/2,(188)3,4/5,6')
        stats=report(chart,13.5)
        self.assertEqual(stats['rapid_pairs'],2)
        self.assertEqual(len(stats['conflicts']),2)
        segments=[dict(start_seconds=0,source_events=chart[:2]),dict(start_seconds=.24,source_events=chart[2:4])]
        guard=TempoGuard(segments,13.5)
        self.assertTrue(guard.fits(0,row('1/2 3'),94))
        self.assertFalse(guard.fits(0,row('1 3/4'),94))
        self.assertFalse(guard.fits(1,row('4/5 6'),188))
        self.assertIsNone(guard.join_cost(((.16,('4',)),),((.24,('4',)),)))

    def test_fixed_lane_with_moving_partner_and_phrase_boundaries(self):
        chart=cells('(188){8}2,2/6,2,2x/5,2-6[8:1]')
        stats=report(chart,13.5)
        self.assertEqual(stats['longest_fixed_lane'],5)
        self.assertEqual(stats['conflicts'][0]['reason'],'fixed_lane_streak')
        segments=[dict(start_seconds=.16*i,source_events=[e]) for i,e in enumerate(chart)]
        guard=TempoGuard(segments,13.5)
        tail=guard.outgoing(segments,[row('2'),row('2/6'),row('2')])
        self.assertIsNone(guard.join_cost(tail,((.50,('2','5')),)))
        self.assertEqual(guard.join_cost(tail,((1.1,('2','5')),)),0.)
        self.assertEqual(guard.join_cost(tail,((.50,('1','5')),)),0.)
        self.assertFalse(report(cells('(120){4}2,2,2,2'),13.5)['conflicts'])


class TempoTraining(unittest.TestCase):
    def test_speed_sensitive_teachers_and_true_chords(self):
        a,b,c,d=[example(t) for t in ('(188){16}2,3,E','(120){16}2,3,E',
                                      '(188){8}2,3,E','(188){16}2,3/5,E')]
        for item in (a,b,c,d):
            annotate_reach_pairs([item],tempo=True)
        self.assertGreater(a['tempo_examples'][0][2],b['tempo_examples'][0][2])
        self.assertFalse(c['tempo_examples'])
        self.assertEqual([(d['text'][i],bad) for i,bad,_,_ in d['tempo_examples']],[(',','/')])
        self.assertEqual({(a['text'][i],bad) for i,bad,_,_ in a['tempo_examples']},{(',','/'),('3','2')})

    def test_prefix_dropout_and_rotation(self):
        left=example('(188){16}2,E',end='15/188')
        right=example('(188){16}4,E',start='15/188')
        annotate_reach_pairs([left,right],tempo=True)
        self.assertTrue(right['tempo_examples'])
        self.assertTrue(all(mark[3]>0 for mark in right['tempo_examples']))
        right['start']='1/2'
        annotate_reach_pairs([left,right],tempo=True)
        self.assertFalse(right['tempo_examples'])
        song=example('(188){16}1,3,4,3,E')
        annotate_reach_pairs([song],tempo=True)
        item=dict(tokens=encode(song['text']),forbidden_tokens=[],prior_phrase=[],reference_phrase=[],
                  tempo_examples=song['tempo_examples'])
        for turn in range(8):
            for mirror in (True,False):
                rotated=example(transform_text(song['text'],turn,mirror))
                annotate_reach_pairs([rotated],tempo=True)
                self.assertEqual(augment_item(item,turn,mirror)['tempo_examples'],rotated['tempo_examples'])

    def test_loss_gradients_padding_and_old_objective(self):
        text='(188){16}1,3,4,E'
        r=example(text)
        annotate_reach_pairs([r],tempo=True)
        item=dict(tokens=encode(text),forbidden_tokens=[],audio=np.ones((8,80),np.float32),
                  global_audio=np.ones((8,80),np.float32),metadata=[.5]*5,chart_type=1,
                  prior_phrase=[],reference_phrase=[],section_roles=[],tempo_examples=r['tempo_examples'])
        batch=collate([item,dict(item,target_prefix=len(text)),dict(item,tokens=[3,2],tempo_examples=[])])
        marks=batch['tempo_examples']
        self.assertFalse(marks[1:].any())
        logits=torch.zeros(3,batch['target'].shape[1],VOCAB_SIZE,requires_grad=True)
        penalty=tempo_hand_loss(logits,batch['target'],marks)
        penalty.backward()
        self.assertLess(logits.grad[0,text.index(','),ALPHABET.index(',')+3],0)
        self.assertGreater(logits.grad[0,text.index(','),ALPHABET.index('/')+3],0)
        self.assertFalse(logits.grad[1:].any())
        predictions=dict(token=logits.detach()[:1],plan=torch.zeros(1,2,12),rhythm=torch.zeros(1,2,16))
        inputs=dict(predictions=predictions,target=batch['target'][:1],plan_valid=torch.ones(1,2,dtype=torch.bool),
                    plan_target=torch.zeros(1,2,12),rhythm_target=torch.zeros(1,2,16),tempo_examples=marks[:1])
        old,parts=context_loss(**inputs,objective_version=HAND_REACH_OBJECTIVE)
        self.assertNotIn('tempo_hand',parts)
        current,parts=context_loss(**inputs)
        self.assertAlmostEqual(float(current-old),.14*float(penalty.detach()),places=5)


if __name__=='__main__':
    unittest.main()
