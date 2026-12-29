"""Destination-time tests for shared context and phrase joins."""
from types import SimpleNamespace
import unittest
import numpy as np

from local_audio_plan_v4 import local_plan_windows, window_contributions
from phrase_continuity import prepare_join
from touch_spacing import touch_targets


class SharedContextTests(unittest.TestCase):
    def test_shared_votes_have_unit_mass_and_never_move_between_bars(self):
        intervals = [(-2.,.1), (9.,11.), (11.,12.), (12.,13.), (13.,15.), (23.,25.), (25.,28.)]
        windows = local_plan_windows(intervals,26.)
        original = [list(w[2]) for w in windows]
        mix = window_contributions(intervals,windows,[])
        weights = np.zeros((3,len(intervals)))
        for i, items in enumerate(mix):
            for bar, w in items:
                weights[i,bar] = w
        np.testing.assert_allclose(weights.sum(axis=0), 1.)
        np.testing.assert_allclose(weights[:,2], [.625,.375,0])
        np.testing.assert_allclose(weights[:,3], [.375,.625,0])
        np.testing.assert_allclose(weights[:,5], [0,.5,.5])
        self.assertEqual(weights[0,0],1.)
        self.assertEqual(weights[-1,-1],1.)
        self.assertEqual([w[2] for w in windows], original)
        split=window_contributions(intervals,windows,[dict(start_seconds=12.)])
        self.assertEqual(dict(split[0])[2],1.)
        self.assertNotIn(3,dict(split[0]))

    def test_full_song_heads_fuse_same_bar_logits_before_normalization(self):
        import torch
        from unittest.mock import patch
        from generate_mct_v4 import TransformerProfile
        from dataset_v2 import SR,HOP
        from music_arrangement import MusicPlan
        from music_labels import MusicTimeline
        class Model:
            def set_section_roles(self,roles):pass
            def prepare_song_heads(self,n):return n
            def set_phrase_context(self,window,rendered):self.start=float(window['start'])
            def predict_heads(self,n,**kwargs):
                p=torch.zeros((1,n,12))
                p[0,:,0]=torch.arange(n)+self.start
                r=torch.zeros((1,n,16))
                r[0,:,0]=self.start/6.
                return p,r
        profile=object.__new__(TransformerProfile)
        profile.model=Model()
        profile.device=torch.device('cpu')
        profile.level=13.5
        profile.difficulty=5
        profile.provenance={'updates':42}
        audio=np.zeros((round(22*SR/HOP),80),np.float32)
        timeline=MusicTimeline(audio,np.zeros(len(audio)),SR/HOP)
        plan=MusicPlan(timeline,[dict(bpm=120,start_seconds=0.,end_seconds=22.)],[],13.5)
        with patch('builtins.print'):
            profile.prepare(audio,120.,0.,[],music_plan=plan)
        np.testing.assert_allclose(profile.plan[4:8,0], [4.,8.,15.,19.])
        self.assertAlmostEqual(plan.dual.rhythm[5,0],np.exp(.5)/(15+np.exp(.5)))
        self.assertEqual(len(profile.provenance['local_plan_windows']),2)

    def test_touch_run_prior_keeps_isolated_swells_rests_and_physical_time(self):
        segments = [dict(start_seconds=i,end_seconds=i+1) for i in range(6)]
        plan = np.zeros((6,12))
        plan[:,4]=[.92,.1,.85,.9,.8,.8]
        original=plan.copy()
        dual=SimpleNamespace(learned=plan,starts=list(range(6)),edges=[(i,i+1) for i in range(6)])
        band=dict(q95=[0,0,0,0,.20])
        segments[4]['silence']=True
        result=touch_targets(segments,dual,band,{2:(0.,1.),3:(1.,0.)})
        self.assertEqual(set(result),{2,3})
        self.assertGreater(result[2]['target'],result[3]['target'])
        self.assertTrue(.20<result[2]['target']<.85)
        segments[3]['semantic_label']='chorus'
        self.assertEqual(touch_targets(segments,dual,band,{}),{})
        self.assertEqual(touch_targets(segments,None,band,{}),{})
        np.testing.assert_array_equal(plan,original)


class SeamTests(unittest.TestCase):
    def test_shared_pulse_allows_echo_only_on_related_unlocked_music(self):
        from phrase_continuity import pulse_costs
        from test_two_bar_dialogue import row
        seg=dict(start_seconds=0.,end_seconds=4.,bpm=120)
        def goals(i,events):
            return [SimpleNamespace(cue=SimpleNamespace(seconds=k*.5,tags=(),strength=.8,change=.1))
                    for k in range(len(events))]
        music=SimpleNamespace(goals=goals,sections=[],timeline=SimpleNamespace(
            landmarks=[SimpleNamespace(seconds=i/2,strength=.8) for i in (0,1,2,4,5,6)]))
        choices=[(0.,dict(row(k),id=k)) for k in ('12348765','12345678','12341234')]
        def run(**options):
            return pulse_costs(music,0,dict(seg,**options),choices)
        result=run()
        self.assertLess(result['12348765'],result['12345678'])
        self.assertLess(result['12345678'],result['12341234'])
        self.assertFalse(run(when_beats=(0,1)))
        self.assertFalse(run(source_events=[]))
        music.sections=[dict(start_seconds=2.)]
        self.assertFalse(run())
        music.sections=[]
        music.timeline.landmarks=music.timeline.landmarks[:4]
        self.assertFalse(run())

    def test_unselected_abac_does_not_block_a_cross_phrase_fit_answer(self):
        from generate_mct_v4 import sequence_plan
        from test_phrase_mirror_recall import example
        from test_two_bar_dialogue import row
        from unittest.mock import Mock
        memory, composer = example()
        source = row('12342567')
        tail = dict(row('34657234'),id='tail',motif='two')
        abac = dict(row('12348745'),id='abac',abac_style='echo_mirror')
        composer.band=None
        composer.chart_type='dx'
        composer.phrase_memory=memory
        composer.transition_risk=lambda p,r:0.
        composer.shortlist=Mock(side_effect=[([(0.,source)],source['y']),
                                            ([(100.,abac),(1.,tail)],tail['y'])])
        memory.fit_returns=Mock(wraps=memory.fit_returns)
        path,_=sequence_plan(composer,None,memory.segments,{},1)
        self.assertEqual(memory.fit_returns.call_count,2)
        self.assertEqual(path[1]['bar_return']['placement'],'left_right')
        self.assertEqual(path[1]['bar_return']['source'],source['id'])
        self.assertEqual(path[1]['events'][4:],tail['events'][4:])

    def test_answer_needs_matching_sound_and_prefers_mirror_to_turn(self):
        from phrase_continuity import Hit, _answer
        def bar(t0,keys,profile=(.87,.29,.83,.54)):
            return tuple(Hit(t0+.5*i,'tap',int(k),False,v,.1)
                         for i,(k,v) in enumerate(zip(keys,profile)))
        prior=bar(0,'1234')
        mirror=_answer(prior,bar(2,'8765'),.5)
        turn=_answer(prior,bar(2,'5678'),.5)
        self.assertLess(mirror,turn)
        self.assertLess(turn,0)
        self.assertEqual(_answer(prior,bar(2,'1234'),.5),0)
        self.assertEqual(_answer(prior,bar(2.1,'8765'),.5),0)
        self.assertEqual(_answer(prior,bar(2,'8765',(.2,.8,.2,.4)),.5),0)

    def test_live_arc_prefers_follow_through_and_allows_a_new_section(self):
        segments=[dict(start_seconds=2*i,bpm=120) for i in range(2)]
        def row(text):
            return dict(id=text,events=[dict(objects=[t]) for t in text.split()])
        def goals(i,events):
            return [SimpleNamespace(target=.4,cue=SimpleNamespace(
                seconds=(2*i)+j*.5,tags=(),strength=.4,change=.1)) for j in range(len(events))]
        music=SimpleNamespace(goals=goals,sections=[])
        rows=[row(s) for s in ('5 6 7', '8 1 2', 'B4 B5 B6')]
        choices=list(enumerate(rows))
        join=prepare_join(music,1,segments,choices)
        costs=join(row('1 2 3 4'))
        self.assertLess(costs['5 6 7'],costs['8 1 2'])
        self.assertLess(costs['8 1 2'],costs['B4 B5 B6'])
        self.assertEqual(join(None),{})
        self.assertFalse(any(join(row('1 2 3')).values()))
        music.sections=[dict(start_seconds=2.)]
        self.assertIsNone(prepare_join(music,1,segments,choices))


if __name__ == '__main__':
    unittest.main()
