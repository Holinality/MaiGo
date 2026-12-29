"""Regression checks for global decisions, timing contracts and beam costs."""
import json
from types import SimpleNamespace
import unittest
import numpy as np

from music_arrangement import MusicPlan
from music_labels import MusicTimeline
from passage_search import PassageSearch
from section_planner import build_plan, SectionPlan, Line, _clock
from test_section_echo import row


def inputs(n=7, labels=None):
    segments=[dict(start_seconds=i*4.,end_seconds=i*4.+4.,bpm=120,begin_beat=i*8) for i in range(n)]
    sound=np.zeros((n*400,80),np.float32)
    sound[:,77]=.75
    onset=np.zeros(len(sound))
    for j in range(n*8):
        sound[j*50:(j+1)*50,64+(j%4)]=1.
        onset[j*50]=(.98,.6,.81,.45)[j%4]
    timeline=MusicTimeline(sound,onset,100)
    sections=labels or [dict(start_seconds=0.,end_seconds=n*4.,label='verse')]
    music=MusicPlan(timeline,segments,sections,13.5)
    raw=np.zeros((n,16),np.float32)
    raw[:,:6]=[.72,.86,.08,.14,.06,.25]
    composer=SimpleNamespace(music_plan=music,hand_flow=SimpleNamespace(selection_cost=lambda *args:0.),
                             target=lambda a,t,e,b:raw[round(t/4)])
    return composer,sound,segments,raw


class WholeSectionTests(unittest.TestCase):
    def test_variable_long_lines_preserve_analyzer_cuts_and_see_future(self):
        composer,sound,segs,raw=inputs()
        before=raw.copy()
        first=build_plan(composer,sound,segs)
        self.assertTrue(any(x.end-x.start>4 for x in first.lines))
        self.assertTrue(any(x.end%4!=0 for x in first.lines))
        self.assertTrue(first.answers)
        self.assertTrue(all(value['reference']<i for i,value in first.answers.items()))
        np.testing.assert_array_equal(before,raw)
        self.assertEqual(json.dumps(first.report(),allow_nan=False),
                         json.dumps(build_plan(composer,sound,segs).report(),allow_nan=False))
        raw[-1,2]=.55
        second=build_plan(composer,sound,segs)
        self.assertGreater(second.targets[0.][2],first.targets[0.][2])
        labels=[dict(start_seconds=0.,end_seconds=13.35,label='intro'),
                dict(start_seconds=13.35,end_seconds=28.,label='verse')]
        composer,sound,segs,raw=inputs(labels=labels)
        plan=build_plan(composer,sound,segs)
        self.assertTrue(any(x.start==13.35 for x in plan.lines))
        self.assertFalse(any(x.start<13.35<x.end for x in plan.lines))
        self.assertEqual(plan.transition(3,12.,.5),0.)

    def test_section_mix_cannot_restore_suppressed_touch(self):
        composer,sound,segs,raw=inputs()
        raw[:,4]=.58
        raw[2,4]=.20
        free=build_plan(composer,sound,segs)
        self.assertGreater(free.targets[8.][4],.20)
        composer.touch_targets={8.:dict(target=.20)}
        capped=build_plan(composer,sound,segs)
        self.assertAlmostEqual(capped.targets[8.][4],.20)
        self.assertTrue(any(i-1 in capped.answers for i in capped.answers))
        self.assertTrue(any(a['alternatives'] for a in capped.answers.values()))
        for i,answer in capped.answers.items():
            self.assertLessEqual(len(answer['alternatives']),1)
            self.assertTrue(all(ref['reference']<i for ref in answer['alternatives']))

    def test_roles_colour_only_supported_changes(self):
        from dataclasses import replace
        from section_planner import _project
        *_,raw=inputs()
        opening=Line(0,'verse',0.,4.,1.,.1,.8,1.,'opening','anchor',None)
        profile=raw[1].copy()
        profile[3]=.5
        def mix(direction,**changes):
            return _project(raw[0],profile,replace(opening,direction=direction,**changes),True)
        start=mix('opening')
        self.assertGreater(mix('build')[8],start[8])
        self.assertGreater(mix('crest')[8],mix('build')[8])
        self.assertGreater(mix('response')[3],start[3])
        self.assertLess(mix('cadence')[5],start[5])
        self.assertGreater(mix('release')[3],start[3])
        np.testing.assert_array_equal(mix('cadence',drum=.9),start)
        np.testing.assert_array_equal(mix('build',focus=None),start)

    def test_rest_breaks_continuation_and_a_flat_sound_has_no_recall(self):
        composer,sound,segs,_=inputs()
        composer.music_plan.timeline.energy[1100:1300]=0
        sound[:,64:76]=0.
        plan=build_plan(composer,sound,segs)
        self.assertFalse(plan.answers)
        self.assertFalse(any(x.start<12<x.end for x in plan.lines))
        composer.music_plan.timeline.energy[:]=0.
        self.assertFalse(build_plan(composer,sound,segs).parts)

    def test_fit_uses_seconds_and_never_reads_key_choices_or_sets_density(self):
        composer,sound,segs,raw=inputs()
        for i,s in enumerate(segs):
            s.update(cells=[dict(beat=str(8*i),start=str(4*i),bpm=120)],
                     source_events=[dict(start=str(4*i),objects=['not chart data'])])
        raw[-1,:2]=[1.,1.15]
        plan=build_plan(composer,sound,segs)
        self.assertTrue(plan.targets)
        self.assertFalse(plan.answers)
        for t,target in plan.targets.items():
            np.testing.assert_array_equal(target[:2],raw[round(t/4),:2])
        sec,beat=_clock([dict(cells=[dict(beat='0',start='1/4',bpm=120),
                                     dict(beat='4',start='9/4',bpm=60)])])
        self.assertAlmostEqual(sec(6),4.25)
        self.assertAlmostEqual(beat(4.25),6.)

    def test_locked_when_preserves_clock_and_complete_targets(self):
        composer,sound,segs,raw=inputs()
        composer.planning_mode='locked-when'
        clock=(0,1,2,3,5,7)
        for s in segs:
            s['when_beats']=clock
        raw[-1,:2]=[1.,1.15]
        plan=build_plan(composer,sound,segs)
        self.assertTrue(plan.targets)
        self.assertFalse(plan.answers)
        for i,s in enumerate(segs):
            self.assertIs(s['when_beats'],clock)
            np.testing.assert_array_equal(plan.targets[4.*i][:2],raw[i,:2])


class BackwardCosts(unittest.TestCase):
    def test_recalled_theme_paid_once_inside_the_actual_line(self):
        composer,_,segs,_=inputs(n=4)
        first=Line(0,'chorus',0.,4.,1.,.5,.3,None,'opening','trace',None)
        answer=Line(1,'chorus',5.,12.,1.,.5,.3,None,'response','trace',0)
        plan=SectionPlan([], [first,answer], {}, {0:0,1:1,2:1}, {})
        taps=row('1 2 3 4 5 6 7 8','t')
        prior=row('1-5[8:1] 2 3 4 5 6 7 8','early')
        quote=row('1 2 3 4-8[8:1] 5 6 7 8','q')
        search=PassageSearch(plan,segs,
                      {i:([(0.,taps),(0.,prior),(0.,quote)],None) for i in range(4)},composer)
        def rank(path,item):
            i=len(path)
            return search.prefix_cost(i,path,item,(),composer.hand_flow,segs[i])
        self.assertEqual(rank([quote],prior),0.)
        self.assertLess(rank([quote],quote),0.)
        self.assertLess(rank([quote,taps],quote),0.)
        self.assertEqual(rank([quote,quote],quote),0.)
        self.assertEqual(rank([quote,dict(quote,id='e',section_parent='q')],quote),0.)
        self.assertEqual(rank([quote,taps,taps],quote),0.)

    def test_echo_uses_mirrored_opening_and_preserves_outgoing_price(self):
        composer,_,segs,_=inputs(n=3)
        line=Line(0,'verse',0.,12.,1.,.5,.3,None,'opening','pulse',None)
        plan=SectionPlan([], [line], {}, {0:0,1:0,2:0}, {})
        a=row('1 2 3 4 1 2 3 4','a')
        b=row('8 7 6 5 1 2 3 4','b')
        search=PassageSearch(plan,segs,{i:([(0.,a)],None) for i in range(3)},composer)
        b.update(section_parent='a')
        search.register_echoes(1,segs[1],[(0.,b)],composer.music_plan)
        delta=search.cost(1,a,b)-search.cost(1,a,a)
        self.assertAlmostEqual(delta,.22*1.2)
        self.assertEqual(search.cost(2,a,a),search.cost(2,b,a))

    def test_final_line_changes_first_decision_and_potential_cancels(self):
        composer,sound,segs,_=inputs(n=3)
        line=Line(0,'verse',0.,12.,1.,.5,.3,None,'opening','ornament',None)
        plan=SectionPlan([], [line], {}, {0:0,1:0,2:0}, {})
        a=row('1 2 3 4 5 6 7 8','a')
        b=row('1h[8:1] 2h[8:1] 3h[8:1] 4h[8:1] 5h[8:1] 6h[8:1] 7h[8:1] 8h[8:1]','b')
        def prepare(end):
            choices={i:([(0.,a),(0.,b)],None) for i in (0,1)}
            choices[2]=([(0.,end)],None)
            return PassageSearch(plan,segs,choices,composer)
        x,y=prepare(a),prepare(b)
        self.assertLess(x.cost(0,None,a),x.cost(0,None,b))
        self.assertGreater(y.cost(0,None,a),y.cost(0,None,b))
        price=x.cost(0,None,b)+x.cost(1,b,b)+x.cost(2,b,a)
        self.assertAlmostEqual(price, x.edges[1][1,1]+x.edges[2][1,0])
        variant=dict(b,id='mirror',section_parent='b')
        self.assertEqual(x.cost(1,b,variant),x.cost(1,b,b))
        plan.parts.pop(1)
        self.assertFalse(prepare(b).edges)


if __name__=='__main__':
    unittest.main()
