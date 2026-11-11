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
