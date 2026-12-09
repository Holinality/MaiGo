"""Real checker, phrase-boundary, cache-scope and unchanged-render regressions."""
from fractions import Fraction
from pathlib import Path
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from planning_harness import CheckerSession,CheckerPool,PlanningHarness,PlanningExhausted
from generate_mct_v4 import sequence_plan,constrained_plan,render_audio_path
from mct_v4_core import render_chart

CONFIG=Path(__file__).with_name('muri-checker.json')
CLEAN='&inote_5=(120){4}1,3,5,7,E\n'
MULTI='&inote_5=(120){4}1/3/5,,,,E\n'


class FinalistReviewTests(unittest.TestCase):
    def test_one_unrenderable_path_does_not_cancel_other_candidates(self):
        from unittest.mock import Mock

        states=[(i,[dict(id=i,events=[])],None,None) for i in range(2)]
        def render(path):
            if path[0]['id']==0:
                raise ValueError('unsupported phrase seam')
            return CLEAN
        checker=Mock()
        checker.check_many.return_value=[dict(passed=True)]
        checker.check.return_value=dict(passed=True)
        harness=PlanningHarness(checker,render,lambda *args:dict(passed=True))
        selected=harness.prune(states,lambda rows,width:rows[:width],width=2)
        self.assertEqual(selected,[states[1]])
        self.assertIs(harness.finish(states,[]),states[1][1])
        self.assertEqual(harness.render_rejections,2)
        checker.check.assert_called_once_with(CLEAN,'full')

    def test_rejected_original_falls_back_to_clean_alternative_in_same_plan(self):
        from unittest.mock import Mock,patch

        original=[dict(id=1,events=[])]
        physical_failure=[dict(id=2,events=[])]
        alternate=[dict(id=3,events=[])]
        targets=[None]
        checker=Mock()
        checker.check.side_effect=lambda text,mode:dict(passed=text!='2')
        reviewer=Mock(side_effect=[
            dict(human_gate=dict(passed=False,reasons=['awkward join'])),
            dict(human_gate=dict(passed=True,reasons=[])),
        ])
        harness=PlanningHarness(checker,lambda path:str(path[0]['id']),
                                lambda *args:dict(passed=True),review_finalist=reviewer)
        composer=SimpleNamespace(shortlist=lambda *args,**kwargs:None,planning_harness=harness)

        def plan(composer,*args):
            if not hasattr(composer,'planning_harness'):
                return original,targets
            states=[(index,path,None,None) for index,path in
                    enumerate((original,physical_failure,alternate))]
            return harness.finish(states,targets),targets

        with patch('generate_mct_v4.sequence_plan',side_effect=plan):
            selected,_=constrained_plan(composer,None,[],{},1)

        self.assertIs(selected,alternate)
        self.assertEqual(harness.original_rejection['type'],'HumanLikeness')
        self.assertEqual([c.args[0] for c in checker.check.call_args_list],['1','2','3'])
        self.assertEqual([c.args[0] for c in reviewer.call_args_list],['1','3'])
        self.assertTrue(harness.selected_review['human_gate']['passed'])

    def test_review_budget_stops_additional_full_checks(self):
        from unittest.mock import Mock

        checker=Mock()
        checker.check.return_value=dict(passed=True)
        reviewer=Mock(return_value=dict(human_gate=dict(passed=False,reasons=['awkward join'])))
        harness=PlanningHarness(checker,lambda path:str(path[0]['id']),
                                lambda *args:dict(passed=True),review_finalist=reviewer,
                                finalist_limit=1)
        states=[(i,[dict(id=i,events=[])],None,None) for i in range(3)]

        with self.assertRaises(PlanningExhausted):
            harness.finish(states,[])

        self.assertEqual(checker.check.call_count,1)
        self.assertEqual(reviewer.call_count,1)
        self.assertEqual(harness.terminal_rejected[-1]['type'],'FinalistBudgetExhausted')
        self.assertIsNone(harness.selected_review)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.checker=CheckerSession(CONFIG,5,limit=64)
        self.addCleanup(self.checker.close)

    def test_static_pass_is_not_a_dynamic_permit_and_cache_is_scoped(self):
        self.assertTrue(self.checker.check(MULTI,'static')['passed'])
        full=self.checker.check(MULTI,'full')
        self.assertFalse(full['passed']);self.assertGreater(full['dynamic_count'],0)
        self.assertEqual(self.checker.check(MULTI,'full'),full)
        self.assertEqual(self.checker.calls,2);self.assertEqual(self.checker.hits,1)

    def test_candidate_tail_is_checked_independently_of_checkpoint_position(self):
        self.assertFalse(self.checker.check(MULTI,'prefix',-.5)['passed'])
        self.assertFalse(self.checker.check(MULTI,'prefix',2.)['passed'])
        self.assertFalse(self.checker.check(MULTI,'full')['passed'])
        self.assertEqual(self.checker.calls,3)

    def test_pool_preserves_order_deduplicates_and_has_one_global_budget(self):
        pool=CheckerPool(CONFIG,5,limit=3,workers=2);self.addCleanup(pool.close)
        results=pool.check_many([(CLEAN,'full',None),(MULTI,'full',None),(CLEAN,'full',None)])
        self.assertEqual([r['passed'] for r in results],[True,False,True]);self.assertEqual(pool.calls,2)
        self.assertTrue(pool.check(MULTI,'static')['passed'])
        with self.assertRaises(PlanningExhausted):pool.check(CLEAN+'\n','full')

    def test_shared_prefix_workers_preserve_accepted_state_and_verdict_order(self):
        import json
        from mct_harness.native_state import NativeStateKernel

        def text(last):
            return '&inote_5=(120){4}'+('1,3,5,7,'*8)+last+'E\n'
        reference=CheckerPool(CONFIG,5,limit=32,workers=1)
        shared=CheckerPool(CONFIG,5,limit=32,workers=1,prefix_workers=2)
        self.addCleanup(reference.close)
        self.addCleanup(shared.close)
        prefix=[(text(''),'prefix',14.)]
        follow=[(text(s),'prefix',16.5) for s in ('2,4,','1/3/5,4,','6,8,','5h[4:1],2,')]

        initial=shared.check_many(prefix)
        self.assertEqual(initial,reference.check_many(prefix))
        actual=shared.check_many(follow)
        self.assertEqual(actual,reference.check_many(follow))
        self.assertTrue(all(report['state_stats']['snapshot_hits']>0 for report in actual))
        self.assertEqual(shared.calls,reference.calls)

        cold=NativeStateKernel(json.loads(CONFIG.read_bytes())['engine'],5)
        for report,(candidate,_,frontier) in zip(actual,follow,strict=True):
            cold.states.clear()
            result=cold.evaluate(candidate,frontier)
            for key in ('passed','static_types','dynamic_types'):
                self.assertEqual(report[key],result[key])
        reused_ticks=actual[-1]['state_stats']['simulated_ticks']-initial[-1]['state_stats']['simulated_ticks']
        self.assertGreater(reused_ticks,0)
        self.assertLess(reused_ticks*2,cold.stats['simulated_ticks'])

    def test_cached_native_tick_preserves_slide_hold_and_touch_verdicts(self):
        import json
        from mct_harness.native_state import NativeStateKernel

        cfg=json.loads(CONFIG.read_text(encoding='utf8'))
        kernel=NativeStateKernel(cfg['engine'],5)
        accelerated=kernel.tick
        native=kernel.judge.JudgeManager.tick
        self.assertIsNot(accelerated,native)
        cases=[CLEAN,MULTI,'&inote_5=(120){8}1w5[4:1],3h[4:1],A4,A5,2,7h[8:1],,,,E\n']
        for text in cases:
            verdicts=[]
            for tick in (native,accelerated):
                kernel.tick=tick
                prepared=kernel.prepare(text,2.)
                result=kernel.simulate(*kernel.simulation_input(prepared))
                checkpoint=result[-1]
                verdicts.append((result[:-1],None if checkpoint is None else
                                 (checkpoint.timer,checkpoint.pad_states,checkpoint.note_pointer)))
            self.assertEqual(*verdicts)

    def test_cached_note_blocks_preserve_clocks_cursors_and_forks(self):
        import json
        from mct_harness.native_state import NativeStateKernel,note_key
        kernel=NativeStateKernel(json.loads(CONFIG.read_bytes())['engine'],5)
        prefix='(177.6){12}'+('1,2/4,,6h[8:1],,,'*5)+'\r\n(88.8){16}'+('A1/2,3,5,7,'*12)
        for ending in ('1w5[4:1],,,E','2-6[8:1],,,E','1w5[4:1],,,E'):
            text='&first=1.5952\n&inote_5='+prefix+ending+'\n'
            raw=kernel._parse(text)
            prepared=kernel.prepare(text,5.)
            self.assertEqual(tuple(map(note_key,raw)),prepared['keys'])
            self.assertEqual([kernel._cursor_tree(n) for n in raw],
                             [kernel._cursor_tree(n) for n in prepared['raw']])
            previous,cursors,notes,target=kernel.simulation_input(prepared)
            kernel.simulate(previous,cursors,notes,target)
        self.assertGreater(kernel.note_blocks.hits,0)
        self.assertIsNone(kernel.note_blocks.read('(120){4}1,||comment\n2,E',0.0))

    def test_audio_phrase_cache_preserves_boundaries_and_variable_end(self):
        from unittest.mock import patch
        from generate_mct_v4 import render_audio_phrase,render_cached_audio
        segments=[dict(begin_beat=i*8,start_seconds=i*4.) for i in range(3)]
        def row(*events):
            return dict(events=[dict(beat=beat,bpm=120,objects=[note]) for beat,note in events])
        a=row(('1/2','1h[8:1]'),('3','4'))
        b=row(('0','2'),('3/2','4-7[8:1]'))
        equal=row(('8','3'))
        cache={}
        with patch('generate_mct_v4.render_audio_phrase',wraps=render_audio_phrase) as render:
            for path,end in (([a],4.),([a,None,b],12.),([a,b,None],12.),([equal,b],8.)):
                args=segments[:len(path)],path,120,0,5,13.8,'sample',end,True
                self.assertEqual(render_cached_audio(*args,cache),render_audio_path(*args))
            self.assertEqual(render.call_count,4)

    def test_malformed_candidate_never_passes(self):
        result=self.checker.check('&inote_5=(120){4}invalid,E\n','full')
        self.assertFalse(result['passed'])

    def test_budget_is_bounded_and_does_not_restart_worker(self):
        self.checker.limit=1;pid=self.checker.process.pid
        self.assertTrue(self.checker.check(CLEAN)['passed'])
        with self.assertRaises(PlanningExhausted):self.checker.check(MULTI)
        self.assertEqual(self.checker.process.pid,pid)

    def test_missing_checker_fails_closed(self):
        import json,tempfile,sys
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'config.json';p.write_text(json.dumps(dict(python=sys.executable,engine=str(Path(tmp)/'missing'))))
            c=CheckerSession(p,5);self.addCleanup(c.close)
            with self.assertRaises(RuntimeError):c.check(CLEAN)

    def test_silent_worker_timeout_closes_launcher_and_reader(self):
        import subprocess,sys,time
        from unittest.mock import patch
        original=subprocess.Popen
        def silent_worker(command,**kwargs):
            return original([sys.executable,'-c','import time; time.sleep(60)'],**kwargs)
        with patch('planning_harness.subprocess.Popen',side_effect=silent_worker):
            c=CheckerSession(CONFIG,5,timeout=.1)
        self.addCleanup(c.close);started=time.monotonic()
        # Exceed the Windows pipe buffer: the request write must time out too.
        with self.assertRaises(RuntimeError):c.check(CLEAN+' '*200000)
        self.assertLess(time.monotonic()-started,10)
        self.assertIsNone(c.process)

    def test_terminal_dynamic_failure_does_not_hide_clean_alternative(self):
        states=[(0.,[dict(id=1,events=[])],None,None),(1.,[dict(id=2,events=[])],None,None)]
        harness=PlanningHarness(self.checker,lambda path:MULTI if path[0]['id']==1 else CLEAN,
            lambda text,path,targets:dict(passed=True,issues=[]))
        self.assertIs(harness.finish(states,[]),states[1][1])
        self.assertEqual(len(harness.terminal_rejected),1)

    def test_failed_quality_does_not_invoke_dynamic_checker(self):
        states=[(0.,[dict(events=[])],None,None)]
        harness=PlanningHarness(self.checker,lambda path:CLEAN,lambda *a:dict(passed=False,issues=[dict(type='DifficultyProfile')]))
        with self.assertRaises(PlanningExhausted):harness.finish(states,[])
        self.assertEqual(self.checker.calls,0)

    def test_cross_phrase_hold_is_kept_and_conflicting_next_choice_is_filtered(self):
        def row(i,beat,text):
            return dict(id=i,motif=str(i),song='fixture',events=[dict(beat=str(beat),bpm=120,objects=[text])],y=np.zeros(16),stats=dict(objects=1,attacks=1))
        held=row(1,7,'1h[2:1]');bad=row(2,0,'1');good=row(3,0,'3')
        segments=[dict(start_seconds=0,end_seconds=4,bpm=120,begin_beat=0),dict(start_seconds=4,end_seconds=8,bpm=120,begin_beat=8)]
        composer=SimpleNamespace(band=None,chart_type='dx',ys=np.ones(16),transition_risk=lambda a,b:0.,
            shortlist=lambda audio,start,end,bpm,**kw: ([(0.,held)] if start==0 else [(0.,bad),(1.,good)],np.zeros(16)))
        render=lambda path:render_audio_path(segments[:len(path)],path,120,0,5,12,'fixture',4*len(path))
        original,targets=sequence_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r['id'] for r in original],[1,2])
        self.assertFalse(self.checker.check(render(original),'full')['passed'])
        composer.planning_harness=PlanningHarness(self.checker,render,lambda *a:dict(passed=True,issues=[]))
        selected,targets=sequence_plan(composer,np.zeros((10,80)),segments,{},1)
        self.assertEqual([r['id'] for r in selected],[1,3])
        self.assertIs(selected[0],held);self.assertIs(selected[1],good)
        self.assertEqual(selected[0]['events'][0]['objects'],['1h[2:1]'])
        self.assertTrue(self.checker.check(render(selected),'full')['passed'])

    def test_original_passing_path_and_render_are_retained(self):
        from unittest.mock import patch
        row=dict(events=[]);path=[row];targets=[None]
        composer=SimpleNamespace(shortlist=lambda *a,**kw:None)
        composer.planning_harness=PlanningHarness(self.checker,lambda p:CLEAN,lambda *a:dict(passed=True))
        with patch('generate_mct_v4.sequence_plan',return_value=(path,targets)) as plan:
            actual,_=constrained_plan(composer,None,[],{},1)
        self.assertIs(actual,path);self.assertEqual(plan.call_count,1)
        self.assertTrue(composer.planning_harness.original_path_reused)

    def test_replanning_retains_mcts_original_slide_reference(self):
        from unittest.mock import patch
        source=[dict(events=[dict(objects=['1-5[4:1]'])]),dict(events=[dict(objects=['3-7[4:1]'])])]
        replacement=[dict(events=[])];targets=[None,None]
        composer=SimpleNamespace(shortlist=lambda *a,**kw:None)
        composer.planning_harness=PlanningHarness(self.checker,lambda p:MULTI,lambda *a:dict(passed=True))
        with patch('generate_mct_v4.sequence_plan',side_effect=[(source,targets),(replacement,targets)]) as plan:
            result,_=constrained_plan(composer,None,[],{},1)
        self.assertIs(result,replacement)
        self.assertEqual(plan.call_args_list[1].args[-1],[1,1])
        self.assertEqual(composer.planning_harness.initial_slide_budget,2)

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_dynamic_cuda_backends_match_native_reports_on_forked_snapshots(self):
        from unittest.mock import patch

        try:
            import cupy
        except ImportError:
            self.skipTest('CuPy unavailable')
        if not cupy.cuda.is_available():
            self.skipTest('CuPy CUDA unavailable')
        clean='&first=1.5952\n&inote_5=(120){4}1,3,5,7,'
        tails=('2,4,','1/3/5,4,','1w5[4:1],3h[4:1],A4,A5,,,',
               '(150){4}Ch[4:1],,1-5[4:1]*-5[4:1],,,,','A4/B4,,1V35[4:1],,,,')
        for backend in ('1','full'):
            with self.subTest(backend=backend):
                with patch.dict('os.environ',{'MCT_DYNAMIC_GPU':backend,'MCT_DYNAMIC_GPU_AUDIT':'1'}):
                    pool=CheckerPool(CONFIG,5,limit=32,workers=1,device='cuda')
                try:
                    self.assertTrue(pool.check(clean+'E\n','prefix',3.5)['passed'])
                    reports=pool.check_many([(clean+tail+'E\n','prefix',6.) for tail in tails])
                    self.assertEqual(reports[1]['dynamic_types'],{'MultiTouch':1})
                    self.assertEqual(pool.state_stats['gpu_native_audits'],6)
                    self.assertGreater(pool.state_stats['snapshot_hits'],0)
                    if backend=='full':
                        self.assertEqual(pool.state_stats['gpu_note_candidates'],6)
                        self.assertEqual(pool.state_stats['gpu_note_fallbacks'],0)
                        contacts=pool.state_stats['gpu_contacts_kernel_seconds']
                        replay=pool.state_stats['gpu_note_kernel_seconds']
                        self.assertGreater(contacts,0)
                        self.assertGreater(replay,0)
                        self.assertLessEqual(contacts+replay,pool.state_stats['gpu_transfer_kernel_seconds'])
                finally:
                    pool.close()

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_mask_transaction_matches_full_native_gate(self):
        pool=CheckerPool(CONFIG,5,limit=32,workers=1,device='cuda');self.addCleanup(pool.close)
        texts=[CLEAN,MULTI,'&inote_5=(120){4}1w5[4:1],,5h[4:1],,,,E\n']
        masks=pool.check_many([(t,'prefix',2.) for t in texts])
        cold=[self.checker.check(t,'full') for t in texts]
        self.assertEqual([m['passed'] for m in masks],[r['passed'] for r in cold])
        self.assertEqual([m['static_types'] for m in masks],[r['static_types'] for r in cold])
        self.assertEqual(pool.workers[0].mask_kernel.device.type,'cuda')
        self.assertEqual(pool.workers[0].mask_batches,1)

    def test_audio_render_is_byte_identical_to_previous_render_recipe(self):
        events=[dict(beat='0',bpm=120,objects=['1']),dict(beat='2',bpm=120,objects=['3h[4:1]'])]
        path=[dict(events=events)];segments=[dict(begin_beat=0,start_seconds=0,end_seconds=4)]
        expected=render_chart(events,120,0,5,12,'fixture',end_beat=Fraction(8),preferred_tail_grid=True)
        self.assertEqual(render_audio_path(segments,path,120,0,5,12,'fixture',4),expected)


if __name__=='__main__':unittest.main()
