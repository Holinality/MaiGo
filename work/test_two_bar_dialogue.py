"""Beat-clock and planning regressions for musical question/answer phrases."""
import copy
from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from chart_schema_v3 import parse_chart
from generate_mct_v4 import (audio_profile_alternatives, fit_segments, prune_with_reserve,
                             render_fit, sequence_plan)
from hand_flow import HandFlow
from human_likeness import _beat_clock, _emotion_score, _rank
from mct_v4_core import metrics
from phrase_dialogue import HALF_TURN, LEFT_RIGHT, PhraseDialogue, _clock, _variant, is_fallback_mirror
from planning_harness import CheckBudgetExhausted, PlanningExhausted, PlanningHarness


def music(pitches=(0,4,0,7), number=1):
    audio = np.zeros((400*number,80),np.float32)
    pulse = np.zeros(len(audio))
    for i,pitch in enumerate(pitches*number):
        audio[i*100:i*100+100,64+pitch] = 1.
        pulse[i*100:i*100+100:50] = (1.,.55)
    audio[:,77] = 1.
    return audio,pulse


def section(first,last,label='chorus'):
    return dict(start_seconds=first,end_seconds=last,label=label)


def row(tokens='12341235'):
    events = [dict(beat=str(i),bpm=120,objects=[note]) for i,note in enumerate(tokens)]
    stats = metrics(events,8)
    return dict(id='source',song='one',motif='one',beats=8,bpm=120,stats=stats,
                y=np.asarray(stats['vector']),events=events)


class TwoBarTests(unittest.TestCase):
    def setUp(self):
        self.audio,self.pulse = music()
        self.segment = dict(start_seconds=0.,end_seconds=4.,begin_beat=0,bpm=120)
        self.composer = SimpleNamespace(
            strain_limits=np.full(2,100.),ys=np.ones(16),game_version=None,risk_weight=0.,
            hand_flow=HandFlow(performance=True),chart_type='dx',band=None)

    def plan(self,seed=42,*,sections=None,segment=None):
        return PhraseDialogue(self.audio,[segment or self.segment],
                              sections or [section(0,4)],self.pulse,100,seed)

    def enabled(self,segment=None):
        return next(plan for plan in (self.plan(i,segment=segment) for i in range(64))
                    if plan.decisions[0]['sampled'])

    def test_seeded_gate_is_probabilistic_and_has_a_cooldown(self):
        draws = [self.plan(i).decisions[0]['sampled'] for i in range(64)]
        self.assertEqual(set(draws),{True,False})
        self.assertEqual(draws,[self.plan(i).decisions[0]['sampled'] for i in range(64)])
        audio,pulse = music(number=8)
        segments = [dict(self.segment, start_seconds=4*i, end_seconds=4*i+4,begin_beat=8*i)
                    for i in range(8)]
        plan = PhraseDialogue(audio,segments,[section(0,32)],pulse,100,42)
        active = [i for i,d in enumerate(plan.decisions.values()) if d['sampled']]
        self.assertTrue(all(j-i>1 for i,j in zip(active,active[1:])))

    def test_systematic_draws_do_not_miss_all_separated_strong_recalls(self):
        audio,pulse = music(number=3)
        segments = [dict(self.segment, start_seconds=4*i, end_seconds=4*i+4,
                         begin_beat=8*i, silence=i==1) for i in range(3)]
        outcomes = set()
        for seed in range(32):
            plan = PhraseDialogue(audio,segments,[section(0,12)],pulse,100,seed)
            trials = list(plan.decisions.values())
            self.assertEqual([d['segment'] for d in trials], [0,2])
            self.assertGreater(sum(d['probability'] for d in trials), 1.)
            self.assertTrue(any(d['sampled'] for d in trials))
            outcomes.add(tuple(d['sampled'] for d in trials))
        self.assertGreater(len(outcomes), 1)

    def test_matched_hold_echo_preserves_modifiers_and_cannot_cross_boundary(self):
        source = row(['1h[4:1]','2','3','4','2h[4:1]','5','3','6'])
        original = copy.deepcopy(source['events'])
        mirror = _variant(source,self.segment,LEFT_RIGHT)
        self.assertEqual(mirror['abac_transform']['echo_source'], 'opening_holds')
        self.assertEqual([e['objects'] for e in mirror['events'][4:6]], [['8h[4:1]'],['7']])
        self.assertEqual(source['events'],original)
        for token in ('2h[4:2]','2bh[4:1]','2xh[4:1]','2','C'):
            source['events'][4]['objects'] = [token]
            self.assertIsNone(_variant(source,self.segment,LEFT_RIGHT))
        for i in (0,4):
            source['events'][i]['objects'] = ['1h[4:3]']
        self.assertIsNone(_variant(source,self.segment,LEFT_RIGHT))

    def test_guard_rejection_does_not_consume_an_echo_slot(self):
        plan = self.enabled()
        self.composer.tempo_guard = SimpleNamespace(
            fits=lambda i,r,bpm: r.get('abac_style')!='echo_mirror')
        source = row()
        options = plan.expand(self.composer,[(0.,source)],0,set(),source['y'],np.ones(16))
        self.assertFalse(any(r.get('abac_style')=='echo_mirror' for _,r in options))
        report = plan.report([options[0][1]])['phrases'][0]
        self.assertGreater(report['rejected_tempo'],0)
        self.assertEqual(report['echo_mirrors'],0)
        self.assertEqual(report['style'],'rotation_180')
        self.assertEqual(report['reason'],'selected')

    def test_requires_two_full_bars_within_one_phrase_and_distinct_ending(self):
        self.assertTrue(self.plan().decisions)
        for change in (dict(end_seconds=3.9),dict(note_end_seconds=3.9),
                       dict(silence=True),dict(begin_beat=2),dict(when_beats=())):
            self.assertFalse(self.plan(segment=dict(self.segment,**change)).decisions)
        self.assertFalse(self.plan(sections=[section(0,2,'verse'),section(2,4)]).decisions)
        self.pulse[200]=0.
        self.assertFalse(self.plan().decisions)
        for pitches in ((0,0,0,0),(0,4,0,4),(0,4,5,7)):
            self.audio,self.pulse = music(pitches)
            self.assertFalse(self.plan().decisions)

    def test_same_donor_on_different_fit_partitions_has_distinct_transition_keys(self):
        source = row('1382647341')
        for i,event in enumerate(source['events']):
            event['beat'] = str(Fraction(i,2))
        def echo(clock):
            return _variant(source,self.segment,LEFT_RIGHT,fixed_beats=tuple(map(Fraction,clock)))
        a = echo([0,1,2,2.5,3,4,5,6,6.5,7])
        b = echo([0,.5,1,2,3,4,4.5,5,6,7])
        self.assertNotEqual(a['events'],b['events'])
        self.assertNotEqual(a['id'],b['id'])
        self.assertEqual(a['source_id'],b['source_id'])

    def test_fit_retains_source_times_and_ignores_its_lanes(self):
        text='&first=0\n&inote_5=(120){4}8,3,1,4,5,7,2,6,E\n'
        segment = fit_segments(text,5,None)[0]
        original = row()
        saved = copy.deepcopy(original['events'])
        plan = self.enabled(segment)
        target = original['y'].copy()
        options = plan.expand(self.composer,[(0.,original)],0.,set(),target,np.ones(16))
        self.assertEqual({v['abac_style'] for _,v in options},
                         {'return','rotation','mirror','echo_mirror','rotation_180'})
        self.composer.shortlist = lambda *a,**kw: (options,target)
        path,_ = sequence_plan(self.composer,self.audio,[segment],{},1)
        self.assertEqual(plan.report(path)['selected'],1)
        self.assertEqual(path[0].get('source_id',path[0]['id']), original['id'])
        self.assertFalse(is_fallback_mirror(path[0]))
        self.assertEqual(plan.report(path)['echo_mirror_segments'],[0])
        self.assertEqual(plan.report(path)['mirror_fallback_segments'],[])
        self.assertEqual(original['events'],saved)
        result = parse_chart(render_fit(text,5,[segment],path,12,0),5)
        self.assertEqual([c['start'] for c in result],[c['start'] for c in parse_chart(text,5)])
        self.assertEqual(''.join(c['objects'][0]['text'] for c in result),'12348735')
        banned = {v['id'] for _,v in options if v.get('abac_transform')}
        self.assertEqual([item[1]['id'] for item in plan.expand(self.composer,[(0.,original)],
                         0.,banned,target,np.ones(16))],['source'])

    def test_fit_sixty_fourth_rest_keeps_real_clock_and_recovers_mirror(self):
        text = '&first=0\n&inote_5=(120){64},{4}' + ','*8 + '8,3,1,4,5,7,2,6,E\n'
        segments = fit_segments(text,5,None)
        pair = segments[1]
        start = pair['start_seconds']
        self.assertEqual(start, 4+1/32)
        np.testing.assert_allclose(_clock(pair), np.arange(33)/8 + start)
        audio = np.pad(self.audio, ((403,0),(0,0)))
        pulse = np.pad(self.pulse, (403,0))
        plans = (PhraseDialogue(audio,segments,[section(0,start+4)],pulse,100,seed)
                 for seed in range(64))
        plan = next(p for p in plans if p.decisions[start]['sampled'])
        self.assertEqual(plan.decisions[start]['phase_beats'],1/16)
        donor = row()
        choices = plan.expand(self.composer,[(0.,donor)],start,set(),donor['y'],np.ones(16))
        best = choices[0][1]
        self.assertEqual(best['abac_style'],'echo_mirror')
        out = render_fit(text,5,segments,[None,best],13.5,0)
        self.assertEqual([c['start'] for c in parse_chart(text,5)],
                         [c['start'] for c in parse_chart(out,5)])
        self.assertEqual(''.join(o['text'] for c in parse_chart(out,5) for o in c['objects']),
                         '12348735')
        crossing = row(['1','2','3','4h[4:2]','1','2','3','5'])
        self.assertIsNone(_variant(crossing,pair,LEFT_RIGHT))

    def test_short_pair_and_late_entry_do_not_become_new_downbeats(self):
        for division,notes in ((64,'8,3,1,4,5,7,2,'),(8,'8,3,1,4,5,7,2,6,')):
            text = '&first=0\n&inote_5=(120){' + str(division) + '},{4}' + ','*8 + notes + 'E\n'
            self.assertIsNone(_clock(fit_segments(text,5,None)[1]))

    def test_locked_grid_without_second_a_does_not_consume_cooldown(self):
        audio,pulse = music(number=2)
        wrong = dict(self.segment,when_beats=(0,1,2,3,4,Fraction(11,2),6,7))
        right = dict(self.segment,start_seconds=4.,end_seconds=8.,begin_beat=8,
                     when_beats=tuple(range(8)))
        for seed in range(4):
            plan = PhraseDialogue(audio,[wrong,right],[section(0,8)],pulse,100,seed)
            self.assertEqual(list(plan.decisions),[4.])

    def test_locked_cadence_does_not_replace_musical_evidence(self):
        segment = dict(self.segment,when_beats=(0,1,2,3,4,5,6,Fraction(15,2)))
        self.assertTrue(self.plan(segment=segment).decisions[0.]['clock_cadence'])
        for pitches in ((0,0,0,7),(0,4,0,0),(0,4,0,4),(0,4,5,7)):
            self.audio,self.pulse = music(pitches)
            self.assertFalse(self.plan(segment=segment).decisions)

    def test_lower_cost_mirror_only_used_after_regular_placements_fail(self):
        from unittest.mock import Mock
        source = row()
        rotated = _variant(source,self.segment,(1,False))
        mirror = _variant(source,self.segment,LEFT_RIGHT,mirror_cadence=True)
        self.assertEqual(''.join(e['objects'][0] for e in mirror['events']),'12348764')
        states = [(-99.,[mirror],None,None),(1.,[rotated],None,None),(2.,[source],None,None)]
        self.assertEqual([s[1][0] for s in prune_with_reserve(states,self.composer)],[rotated,source])
        checker=Mock(calls=0,limit=50)
        checker.check_many.side_effect=lambda requests: [dict(passed=text.startswith('mirror')) for text,*_ in requests]
        harness=PlanningHarness(checker,lambda path:path[-1].get('abac_style','plain'),None)
        selected=prune_with_reserve(states,self.composer,harness)
        self.assertIs(selected[0][1][0],mirror)
        self.assertEqual([[request[0] for request in call.args[0]] for call in checker.check_many.call_args_list],
                         [['rotation','plain'],['mirror']])
        checker.calls=checker.limit
        with self.assertRaises(PlanningExhausted):
            prune_with_reserve(states,self.composer,harness)

    def test_locked_echo_prefers_mirror_then_half_turn(self):
        segment=dict(self.segment,when_beats=tuple(map(Fraction,range(8))))
        plan=self.enabled(segment)
        source=row()
        banned=set()
        for style,keys in [('echo_mirror','12348735'),('rotation_180','12345635')]:
            options=plan.expand(self.composer,[(0.,source)],0.,banned,source['y'],np.ones(16))
            self.composer.shortlist=lambda *a,**kw: (options,source['y'])
            path,_=sequence_plan(self.composer,self.audio,[segment],{},1)
            best=path[0]
            self.assertEqual(best['abac_style'],style)
            self.assertEqual(''.join(e['objects'][0] for e in best['events']),keys)
            self.assertEqual(plan.report(path)['half_turn_segments'],[0] if style=='rotation_180' else [])
            banned.add(best['id'])

    def test_high_effort_mirror_gives_way_to_half_turn(self):
        from unittest.mock import patch
        plan=self.enabled()
        source=row()
        def effort(index,segment,candidate):
            return 1.1 if candidate.get('abac_style')=='echo_mirror' else .15
        with patch.object(self.composer.hand_flow,'selection_cost',side_effect=effort):
            options=plan.expand(self.composer,[(0.,source)],0.,set(),source['y'],np.ones(16))
        self.assertFalse(any(c.get('abac_style')=='echo_mirror' for _,c in options))
        self.assertEqual(options[0][1]['abac_style'],'rotation_180')

    def test_native_mirror_is_not_flipped_twice_or_confused_with_repeated_ab(self):
        source=row('12348735')
        plan=self.enabled()
        self.assertEqual(plan.reserve([source],[0],0.),[0])
        options=plan.expand(self.composer,[(0.,source)],0.,set(),source['y'],np.ones(16))
        best=options[0][1]
        self.assertEqual(best['abac_style'],'echo_mirror')
        self.assertTrue(best['abac_native'])
        self.assertEqual(best['id'],source['id'])
        self.assertIs(best['events'],source['events'])
        for keys in ('12348765','12345678','12341234'):
            self.assertIsNone(_variant(row(keys),self.segment,LEFT_RIGHT))

    def test_answer_must_differ_from_both_opening_and_echo(self):
        self.assertIsNone(_variant(row('12121235'),self.segment,LEFT_RIGHT))
        source = row('46834625')
        source['events'][0]['objects'] = ['4x','7x']
        source['events'][2]['objects'] = ['2x','5x']
        source['events'][4]['objects'] = ['4x','7x']
        # Mirroring A gives 5x/2x,3, the same physical gesture as B.
        self.assertIsNone(_variant(source,self.segment,LEFT_RIGHT))
        self.assertIsNotNone(_variant(source,self.segment,HALF_TURN))

    def test_echo_direction_comes_from_a_even_when_donor_starts_elsewhere(self):
        source=row('12342335')
        for placement,keys in [(LEFT_RIGHT,'12348735'),(HALF_TURN,'12345635')]:
            result=_variant(source,self.segment,placement)
            self.assertEqual(''.join(e['objects'][0] for e in result['events']),keys)
            self.assertEqual(result['abac_transform']['cadence'],(0,False))
            self.assertEqual(result['abac_transform']['placement'],placement)

    def test_nonrigid_tap_echo_preserves_clock_counts_and_other_phrases(self):
        source = row('12341435')
        original = copy.deepcopy(source)
        ids = set()
        for placement,keys in [(LEFT_RIGHT,'87'),(HALF_TURN,'56')]:
            result = _variant(source,self.segment,placement)
            self.assertEqual(result['abac_transform']['echo_source'],'opening_taps')
            self.assertEqual(''.join(e['objects'][0] for e in result['events'][4:6]),keys)
            self.assertEqual(result['events'][:4],source['events'][:4])
            self.assertEqual(result['events'][6:],source['events'][6:])
            self.assertEqual([e['beat'] for e in result['events']],list('01234567'))
            self.assertEqual(result['stats']['objects'],source['stats']['objects'])
            ids.add(result['id'])
        self.assertEqual(len(ids),2)
        self.assertEqual(source['events'],original['events'])
        for different in (['1','2'],['1x'],['1b'],['1h[4:1]'],['1<4[8:1]'],['B1']):
            source['events'][4]['objects'] = different
            self.assertIsNone(_variant(source,self.segment,LEFT_RIGHT))

    def test_directional_slide_and_offset_touch_keep_timing_and_cadence(self):
        source=row(['1<4[8:1]','D2','3','4','1<4[8:1]','D2','3','5'])
        for placement,expected in [(LEFT_RIGHT,['8>5[8:1]','D8']),(HALF_TURN,['5>8[8:1]','D6'])]:
            result=_variant(source,self.segment,placement)
            self.assertEqual([e['objects'][0] for e in result['events'][4:6]],expected)
            self.assertEqual(result['events'][6:],source['events'][6:])
        source=row(['1','2h[4:2]','3','4','1','2h[4:2]','3','5'])
        for placement in (LEFT_RIGHT,HALF_TURN):
            self.assertIsNone(_variant(source,self.segment,placement))

    def test_whole_donor_mirror_cannot_win_on_score(self):
        from chart_geometry_v4 import transform_row
        source=row()
        mirror=transform_row(source,7,True)
        self.composer.shortlist=lambda *a,**kw: ([(-40.,mirror),(5.,source)],source['y'])
        result,_=sequence_plan(self.composer,self.audio,[self.segment],{},1)
        self.assertIs(result[0],source)

    def test_check_budget_is_not_evidence_that_normal_choices_failed(self):
        from unittest.mock import Mock
        source=row()
        reflected=_variant(source,self.segment,LEFT_RIGHT,mirror_cadence=True)
        states=[(i,[dict(source,id=i)],None,None) for i in range(4)]
        states.append((-99.,[reflected],None,None))
        checker=Mock(calls=0,limit=3)
        harness=PlanningHarness(checker,lambda path:str(path[-1]['id']),None)
        checker.check_many.side_effect=[[dict(passed=True),dict(passed=False)], CheckBudgetExhausted()]
        result=prune_with_reserve(states,self.composer,harness,width=2)
        self.assertEqual(result,[states[0]])
        checker.check_many.side_effect=CheckBudgetExhausted()
        with self.assertRaises(CheckBudgetExhausted):
            prune_with_reserve(states,self.composer,harness,width=2)
        self.assertEqual(checker.check_many.call_count,3)

    def test_mirrored_ending_waits_for_regular_reserve_and_keeps_trailing_rest(self):
        from unittest.mock import Mock
        source=row()
        reflected=_variant(source,self.segment,LEFT_RIGHT,mirror_cadence=True)
        options=[(i,dict(source,id=i)) for i in range(17)]+[(-99.,reflected)]
        self.composer.shortlist=lambda *a,**kw: (options,source['y'])
        checker=Mock(calls=0,limit=128)
        checker.check_many.side_effect=lambda batch:[dict(passed=True) for _ in batch]
        checker.check.return_value=dict(passed=True)
        seen=[]
        def review(text,path,targets):
            seen.append(path[0]['id'])
            return dict(passed=is_fallback_mirror(path[0]),issues=[dict(type='DifficultyProfile')])
        harness=PlanningHarness(checker,lambda path:str(path[0]['id']),review)
        self.composer.planning_harness=harness
        rest=dict(self.segment,start_seconds=4,end_seconds=8,begin_beat=8,silence=True)
        path,_=sequence_plan(self.composer,self.audio,[self.segment,rest],{},1)
        self.assertEqual(seen,[*range(17),reflected['id']])
        self.assertEqual(path,[reflected,None])
        self.assertEqual(harness.reserve_endings,2)

    def test_hold_reaching_across_faster_fit_bar_blocks_reorientation(self):
        text='&first=0\n&inote_5=(120){4}1,2,3,(240)4,1,2,3,5,E\n'
        original=row(['1','2','3h[4:2]','4','1','2','3h[4:1]','5'])
        self.assertIsNotNone(_variant(original,self.segment,(1,False)))
        self.assertIsNone(_variant(original,fit_segments(text,5,None)[0],(1,False)))

    def test_no_new_actions_or_unrelated_mirrors(self):
        base = row()
        seg = dict(self.segment,when_beats=tuple(map(Fraction,range(8))))
        candidate = _variant(base,seg,(7,True))
        self.assertEqual([e['beat'] for e in candidate['events']],[str(i) for i in range(8)])
        self.assertEqual(candidate['stats']['objects'],8)
        self.assertIsNone(_variant(row(['1','2','3','4h[4:2]','1','2','3','5']),seg,(7,True)))
        base['events'][5]['beat']='11/2'
        self.assertIsNone(_variant(base,seg,(7,True)))
        self.assertIsNone(_variant(row(['C','C','3','4','C','C','3','5']),seg,(7,True)))

    def test_uncomfortable_variants_do_not_enter_the_beam(self):
        plan = self.enabled()
        source = row('15261524')
        self.assertIsNotNone(_variant(source,self.segment,(7,True)))
        choices = [(0.,source)]
        options=plan.expand(self.composer,choices,0,set(),source['y'],np.ones(16))
        self.assertFalse(any(is_fallback_mirror(item) for _,item in options))
        self.composer.strain_limits=np.zeros(2)
        source = row()
        choices = [(0.,source)]
        self.assertEqual(plan.expand(self.composer,choices,0,set(),source['y'],np.ones(16)),choices)

    def test_real_beat_clock_integrates_tempo_and_fractional_sections(self):
        text='&first=0\n&inote_5=(120){4}1,2,3,4,(240)5,6,7,8,E\n'
        cells=parse_chart(text,5)
        beat_at=_beat_clock(cells)
        self.assertEqual(beat_at(2.5)-beat_at(1.5),3.)
        grid=_clock(fit_segments(text,5,None)[0])
        self.assertEqual([grid[0],grid[16],grid[32]],[0.,2.,3.])
        np.testing.assert_array_equal(_rank([2.,1.,2.,2.]),[2.,0.,2.,2.])
        audio=np.zeros((400,80))
        audio[:,76:78]=1.
        self.assertIsNone(_emotion_score(cells,audio,[section(i,i+1) for i in range(3)]))

    def test_missing_touch_can_use_same_clock_earlier_phrase_without_changing_echo(self):
        echo=_variant(row(),self.segment,LEFT_RIGHT)
        plain=dict(row(),id='plain')
        touch=dict(row(['B1','2','3','4','1','2','3','5']),id='touch')
        offbeat=copy.deepcopy(touch)
        offbeat.update(id='offbeat')
        offbeat['events'][1]['beat']='3/2'
        fallback=dict(touch,id='mirrored',geometry={'mirror':True})
        self.composer.band=dict(q05=[0.]*16)
        self.composer.band['q05'][4]=.1
        self.composer.hand_flow=None
        path=[plain,echo]
        states=[(1.,path,None,None)]
        choices=([(-5.,offbeat),(-4.,fallback),(0.,plain),(2.,touch)],None)
        alternatives=audio_profile_alternatives(states,{0:choices,1:choices},[],self.composer)
        self.assertEqual(len(alternatives),1)
        self.assertEqual(alternatives[0][1],[touch,echo])
        self.assertEqual(path,[plain,echo])
        self.assertFalse(audio_profile_alternatives(alternatives,{0:choices},[],self.composer))

    def test_profile_reserve_preserves_clock_and_counts_before_cheaper_additions(self):
        plain=dict(row(),id='plain')
        touch=dict(row(['B1','2','3','4','1','2','3','5']),id='touch')
        chord=copy.deepcopy(plain)
        chord['id']='chord'
        chord['events'][0]['objects'].append('B1')
        chord['stats']=metrics(chord['events'],8)
        extra=copy.deepcopy(plain)
        extra['events'].insert(1,dict(beat='1/2',bpm=120,objects=['B1']))
        extra['stats']=metrics(extra['events'],8)
        self.composer.band=dict(q05=[0.]*16)
        self.composer.band['q05'][4]=.13
        self.composer.hand_flow=None
        choices=[(i,dict(extra,id=i)) for i in range(16)]+[(0.,plain),(40.,touch),(20.,chord)]
        candidates={0:(choices,None)}
        states=[(0.,[plain],None,None)]
        result=audio_profile_alternatives(states,candidates,[self.segment],self.composer)
        self.assertEqual([path[0]['id'] for _,path,_,_ in result],['touch','chord',*range(10)])
        self.assertEqual(len(result),12)
        # The same chart extends the first beam but exactly matches the second.
        # Its exact-clock priority must survive deduplication.
        dense=copy.deepcopy(extra)
        dense['id']='dense'
        dense['events'][1]['objects']=['2']
        dense['stats']=metrics(dense['events'],8)
        states.append((0.,[dense],None,None))
        result=audio_profile_alternatives(states,candidates,[self.segment],self.composer)
        self.assertEqual([path[0]['id'] for _,path,_,_ in result],list(range(12)))

    def test_native_echo_counts_are_distinct_from_additional_transform_quotas(self):
        from phrase_dialogue import QUOTAS
        native,source=row('12348735'),row()
        plan=self.enabled()
        choices=[(0.,dict(native,id=f'n{i}')) for i in range(6)]
        choices.extend((0.,dict(source,id=f's{i}')) for i in range(7))
        result=plan.expand(self.composer,choices,0.,set(),source['y'],np.ones(16))
        report=plan.report([result[0][1]])['phrases'][0]
        self.assertEqual(report['native_by_style']['echo_mirror'],6)
        self.assertEqual(report['added_by_style']['echo_mirror'],QUOTAS['echo_mirror'])
        self.assertEqual(report['echo_mirrors'],6+QUOTAS['echo_mirror'])
        self.assertEqual(len(result),len(choices)+sum(report['added_by_style'].values()))
        self.assertEqual(report['candidates']+report['mirror_reserve'],len(result))

    def test_fractional_shortfall_needs_one_complete_touch_before_beam_cut(self):
        from unittest.mock import patch
        plain=dict(row(),id='plain')
        touch=dict(row(['B1','2','3','4','1','2','3','5']),id='touch')
        self.composer.band=dict(q05=[0.]*16,q95=[5.]*16)
        self.composer.band['q05'][4]=.13  # 1.04 touches, before one-object rounding slack.
        self.composer.hand_flow=None
        self.composer.shortlist=lambda *a,**kw: ([(0.,plain),(.8,touch)],plain['y'])
        with patch('generate_mct_v4.prune_beam',side_effect=lambda states,*args:[min(states,key=lambda s:s[0])]):
            path,_=sequence_plan(self.composer,self.audio,[self.segment],{},1)
        self.assertIs(path[0],touch)


if __name__=='__main__':
    unittest.main()
