"""Incremental native-state decisions must equal a cold MaiMuriDX audit."""
import json
from pathlib import Path
import tempfile
import unittest
from mct_harness.native_state import NativeStateKernel
from mct_v4_core import render_chart
from audit_maimuridx import audit


class StateParityTests(unittest.TestCase):
    def setUp(self):
        self.engine=Path(json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf8'))['engine'])
        self.kernel=NativeStateKernel(self.engine,5)
        self.folder=tempfile.TemporaryDirectory();self.addCleanup(self.folder.cleanup)
        self.file=Path(self.folder.name)/'chart.txt'

    def compare(self,events,end,expected=None):
        text=render_chart(events,120,0,5,12,'fixture',end_beat=end)
        self.file.write_text(text,encoding='utf8')
        reference=audit(self.file,self.engine,5)
        actual=self.kernel.evaluate(text,float(end)/2)
        for key in (('passed','static_types','dynamic_types') if actual.get('dynamic_evaluated',True) else ('passed','static_types')):
            self.assertEqual(actual[key],reference[key],(key,events,actual,reference))
        if expected is not None:self.assertEqual(actual['passed'],expected,(actual,reference))
        return actual

    def test_extending_valid_history_reuses_snapshots(self):
        events=[]
        for segment in range(12):
            base=8*segment
            for beat,notes in ((0,['1']),(1,['3h[4:1]']),(4,['5-1[4:1]'])):
                events.append(dict(beat=str(base+beat),bpm=120,objects=notes))
            self.compare(events,base+8,True)
        self.assertGreaterEqual(self.kernel.stats['snapshot_hits'],10)
        self.assertLess(self.kernel.stats['simulated_ticks'],180*80)

    def test_rejected_branch_does_not_change_parent_and_hold_carries(self):
        first=[dict(beat='7',bpm=120,objects=['1h[2:1]'])]
        self.compare(first,8,True)
        bad=first+[dict(beat='8',bpm=120,objects=['1'])]
        self.compare(bad,16,False)
        good=first+[dict(beat='8',bpm=120,objects=['3'])]
        self.compare(good,16,True)
        self.compare(bad,16,False)
        self.assertGreater(self.kernel.stats['snapshot_hits'],0)

    def test_wifi_touch_hold_and_multi_track_branches_match_oracle(self):
        events=[]
        patterns=[['1w5[4:1]'],['Ch[4:1]'],['B1','5'],['1-5[4:1]*-5[4:1]']]
        for i,notes in enumerate(patterns):
            proposal=events+[dict(beat=str(i*8),bpm=120,objects=notes)]
            result=self.compare(proposal,(i+1)*8)
            if result['passed']:events=proposal
        triple=events+[dict(beat='32',bpm=120,objects=['1','3','5'])]
        self.compare(triple,40,False)

    def test_changed_old_geometry_never_reuses_incompatible_state(self):
        prefix=[dict(beat='0',bpm=120,objects=['1']),dict(beat='4',bpm=120,objects=['3'])]
        self.compare(prefix,8,True)
        changed=[dict(beat='0',bpm=120,objects=['2']),dict(beat='4',bpm=120,objects=['3']),dict(beat='8',bpm=120,objects=['5'])]
        hits=self.kernel.stats['snapshot_hits'];self.compare(changed,16,True)
        self.assertEqual(self.kernel.stats['snapshot_hits'],hits)

    def test_static_feasible_space_reuses_only_identical_live_geometry(self):
        def prefix(lane,held='1'):
            return [dict(beat='0',bpm=120,objects=[lane]),dict(beat='7',bpm=120,objects=[held+'h[2:1]'])]
        a=prefix('1');b=prefix('2')
        self.compare(a,8,True);self.compare(b,8,True)
        tail=dict(beat='8',bpm=120,objects=['1'])
        self.compare(a+[tail],16,False)
        cached=self.compare(b+[tail],16,False)
        self.assertTrue(cached['reused_constraints'])
        c=prefix('2','3');self.compare(c,8,True)
        self.compare(c+[tail],16,True)

    def test_tempo_change_and_fractional_offset_match_full_native_replay(self):
        bodies=['(120){4}1,3,5,7,1,3,5,7,',
                '(180){4}1w5[4:1],,,,B1,5,3,7,',
                '(150){4}Ch[4:1],,3,,5-1[4:1],,,,']
        body='';seconds=1.5952
        for part,width in zip(bodies,(4.,8/3,3.2)):
            body+=part;seconds+=width
            text='&first=1.5952\n&inote_5='+body+'E\n'
            self.file.write_text(text,encoding='utf8');reference=audit(self.file,self.engine,5)
            actual=self.kernel.evaluate(text,seconds)
            self.assertEqual(actual['passed'],reference['passed'],(actual,reference))
            if actual.get('dynamic_evaluated'):
                self.assertEqual(actual['dynamic_types'],reference['dynamic_types'])


if __name__=='__main__':unittest.main()
