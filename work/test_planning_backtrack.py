from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from planning_harness import CheckerSession,PlanningHarness
from generate_mct_v4 import audio_count_budgets,sequence_plan,constrained_plan,prune_beam,render_audio_path


class LocalBacktrackTest(unittest.TestCase):
    def test_initial_beam_dead_end_recovers_and_publishes_the_original_attacks(self):
        from quality_gate import publish_candidate

        def donor(i, beat, key):
            return dict(id=i, motif=str(i), song='fixture', y=np.zeros(16),
                        events=[dict(beat=beat,bpm=120,objects=[key])],
                        stats=dict(objects=1,attacks=1))
        # 1/4 and 1/3 are both legal grids. Their cross-phrase gap needs a
        # 48-division grid, so only the seventeenth opening fits the next note.
        openings=[(i,donor(i,'1/4','1')) for i in range(16)]
        openings.append((16,donor(16,'0','3')))
        second=donor(20,'1/3','6')
        segments=[dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=0),
                  dict(start_seconds=4,end_seconds=8,bpm=120,begin_beat=8)]
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),transition_risk=lambda a,b:0.,
            shortlist=lambda audio,start,end,bpm,**kw:(openings if start==0 else [(0,second)],np.zeros(16)))
        config=Path(__file__).with_name('muri-checker.json')
        checker=CheckerSession(config,5,limit=64)
        self.addCleanup(checker.close)
        render=lambda path:render_audio_path(segments[:len(path)],path,120,0,5,12,'fixture',4*len(path))
        harness=PlanningHarness(checker,render,lambda *args:dict(passed=True,issues=[]))
        composer.planning_harness=harness
        path,_=constrained_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r['id'] for r in path],[16,20])
        self.assertEqual(harness.original_rejection['type'],'BeamExhausted')
        self.assertEqual(len(harness.backtracks),1)
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'maidata.txt'
            verdict=publish_candidate(render(path),output,5,config,audio_bar_grid=True,
                                      contract={'event_times':['0','25/6'],'audio_seconds':8})
            self.assertTrue(verdict['passed'],verdict)
            self.assertTrue(output.exists())

    def test_rejected_endings_keep_the_reserve_and_trailing_rest(self):
        from unittest.mock import Mock
        rows=[dict(id=i,motif=str(i),song='fixture',events=[dict(beat='0',bpm=120,objects=['1'])],
                   y=np.zeros(16),stats=dict(objects=1,attacks=1)) for i in range(17)]
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),transition_risk=lambda a,b:0.,
            shortlist=lambda *args,**kwargs:(list(enumerate(rows)),np.zeros(16)))
        checker=Mock(calls=0,limit=64)
        checker.check_many.side_effect=lambda batch:[dict(passed=True) for _ in batch]
        checker.check.return_value=dict(passed=True)
        def quality(text,path,targets):
            return dict(passed=path[0]['id']==16,issues=[dict(type='DifficultyProfile')])
        harness=PlanningHarness(checker,lambda path:str([r and r['id'] for r in path]),quality)
        composer.planning_harness=harness
        segments=[dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=0),
                  dict(start_seconds=4,end_seconds=8,bpm=120,begin_beat=8,silence=True)]
        path,_=constrained_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r and r['id'] for r in path],[16,None])
        self.assertEqual(harness.reserve_endings,1)
        checker.check.assert_called_with('[16, None]','full')

    def test_family_representatives_refill_duplicate_beam_slots(self):
        band=dict(q05=[0,0,.1,.1,.1,.1,0,0,.1])
        states=[(i,[dict(id=i,events=[],stats=dict(objects=8,attacks=8,slides=1,
                       holds=1,touches=1,each=1))],None,None) for i in range(20)]
        self.assertEqual(len(prune_beam(states,SimpleNamespace(band=band,chart_type='dx'),16)),16)

    def test_last_phrase_prefers_achievable_whole_song_upper_bound(self):
        from mct_v4_core import metrics
        band=dict(q05=[0.]*16,q95=[1.]*16)
        band['q95'][5]=.25
        rows=[]
        for i,chords in enumerate((5,2)):
            events=[dict(beat=str(j),bpm=120,objects=['1','5'] if j<chords else ['2']) for j in range(8)]
            stats=metrics(events,8)
            rows.append(dict(id=i,motif=str(i),song='fixture',events=events,y=np.array(stats['vector']),stats=stats))
        composer=SimpleNamespace(band=band,chart_type='standard',ys=np.ones(16),
                                 shortlist=lambda *args,**kwargs:([(0,rows[0]),(1,rows[1])],np.zeros(16)))
        segment=dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=0)
        result,_=sequence_plan(composer,np.zeros((10,80)),[segment],{},1)
        self.assertIs(result[0],rows[1])

    def test_fit_fixed_count_precheck_agrees_with_published_density(self):
        from generate_mct_v4 import fixed_density_issue,quality
        from chart_schema_v3 import parse_chart
        chart='&inote_5=(120){4}1,,3,,5,,7,,E'
        cells=parse_chart(chart,5)
        band=dict(q05=[0.]*16,q95=[4.]*16,ring_p99=20)
        for lower,upper in ((.2,.8),(.51,.8),(.1,.49)):
            band['q05'][0],band['q95'][0]=np.log1p(lower),np.log1p(upper)
            issue=fixed_density_issue(cells,band)
            verdict=quality(chart,5,{'bands':{'12':band}},12.,[],[],'standard')
            self.assertEqual(issue is None,verdict['passed'])
            if issue:self.assertEqual((issue['attacks'],issue['beats']),(4,8))

    def test_early_audio_choices_reserve_capacity_for_an_authored_rest(self):
        segments=[dict(start_seconds=i*4,end_seconds=(i+1)*4,bpm=120,silence=i==1) for i in range(3)]
        calls=[]
        def shortlist(audio,start,end,bpm,**kwargs):
            calls.append(start)
            counts=(2,8) if start==0 else (2,)
            return [(0,dict(stats=dict(attacks=n,objects=n))) for n in counts],None
        minimum=np.log1p(10/24)
        composer=SimpleNamespace(band=dict(q05=[minimum]*2,q95=[1]*2),shortlist=shortlist)
        _,limits=audio_count_budgets(composer,None,segments,{})
        self.assertEqual(calls,[0,8])
        soft_min,_,hard_min,_=limits[0]
        np.testing.assert_allclose(soft_min,[8,8])
        np.testing.assert_allclose(hard_min,[8,8])

    def test_previous_safe_choice_is_reconsidered_at_a_later_dead_end(self):
        def row(i,beat,text):
            return dict(id=i,motif=str(i),song='fixture',events=[dict(beat=str(beat),bpm=120,objects=[text])],y=np.zeros(16),stats=dict(objects=1,attacks=1))
        bad_prefix=row(1,7,'1h[2:1]');good_prefix=row(3,7,'3h[2:1]');next_row=row(2,0,'1')
        segments=[dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=0),dict(start_seconds=4,end_seconds=8,bpm=120,begin_beat=8)]
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),transition_risk=lambda a,b:0.,
            shortlist=lambda audio,start,end,bpm,**kw: ([(0.,bad_prefix),(1.,good_prefix)] if start==0 else [(0.,next_row)],np.zeros(16)))
        checker=CheckerSession(Path(__file__).with_name('muri-checker.json'),5,limit=64);self.addCleanup(checker.close)
        render=lambda path:render_audio_path(segments[:len(path)],path,120,0,5,12,'fixture',4*len(path))
        composer.planning_harness=PlanningHarness(checker,render,lambda *a:dict(passed=True,issues=[]))
        with patch('generate_mct_v4.prune_beam',side_effect=lambda states,composer,width:sorted(states,key=lambda s:s[0])[:1]):
            selected,_=sequence_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r['id'] for r in selected],[3,2])
        self.assertEqual(len(composer.planning_harness.backtracks),1)
        self.assertTrue(checker.check(render(selected),'full')['passed'])
        self.assertEqual(selected[0]['events'][0]['objects'],['3h[2:1]'])

if __name__=='__main__':unittest.main()
