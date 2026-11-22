from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from planning_harness import CheckerSession,PlanningHarness
from generate_mct_v4 import sequence_plan,render_audio_path


class LocalBacktrackTest(unittest.TestCase):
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
