"""Tensor static masks must match the configured MaiMuriDX oracle."""
import json
import io
from contextlib import redirect_stdout
import math
import sys
import unittest
from pathlib import Path

import torch

from mct_harness.static_masks import StaticMaskKernel, compile_static


class StaticMaskParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg=json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf8'))
        cls.engine=Path(cfg['engine']).resolve()
        sys.path.insert(0,str(cls.engine))
        import core, judge
        from majparse import SimaiParser
        from strict_policy_v041 import apply_policy
        apply_policy(core,judge)
        cls.core,cls.judge,cls.parser=core,judge,SimaiParser
        if Path(core.__file__).resolve().parent != cls.engine:
            raise RuntimeError('muri-checker engine binding mismatch')

    def compare(self, bodies, device='cpu'):
        packets=[]; expected=[]
        for case in bodies:
            body,offset=(case[0],case[1]) if isinstance(case,tuple) else (case,0.)
            chart=self.parser.parse_simai_chart(body,offset)
            if isinstance(case,tuple) and len(case)==3:
                chart[1].moment=chart[0].moment+case[2]
            self.parser.post_parse_workup(chart)
            with redirect_stdout(io.StringIO()):records=self.judge.StaticMuriChecker.check(chart)
            counts={}
            for rec in records: counts[rec['type']]=counts.get(rec['type'],0)+1
            expected.append(dict(passed=not records,static_count=len(records),static_types=counts))
            packets.append(compile_static(chart,self.core))
        self.assertEqual(StaticMaskKernel(device).evaluate(packets),expected)

    def case_table(self):
        return [
            # exact overlap boundary and hold/touchhold lifetime boundaries
            '(120){4}1,1,', '(120){4}1h[4:1],1,',
            '(120){4}1h[4:1],1h[4:1],', '(120){4}A1,A1,',
            '(120){4}A1h[4:1],A1,',
            # Pad A8 is pad value zero at moment zero; padded track contacts
            # must not create an additional zero-time collision.
            '(120){4}A8,1w5[4:1],,,,,',
            # chained contacts, repeated segments, Wifi's three tail lanes
            '(120){4}1-3[4:1],,3,', '(120){4}1-3[4:1]-5[4:1],,3,5,',
            # multiple tracks in one chart and mixed contact widths in one batch
            '(120){4}1-3[4:1],5-7[4:1],,3,5,',
            '(120){4}1w5[4:1],,4,5,6,',
            # BPM and parser offset are independent actual parameters
            ('(180){4}1w5[4:1],,4,5,6,', 37.),
            ('(120){4}1h[4:1],,,1,', 23.),
            '(120){4}1w5[4:1],,5h[4:1],,,,',
        ]

    def test_cpu_native_parity(self):
        self.compare(self.case_table(), 'cpu')

    def test_exact_overlay_boundary_and_neighbors(self):
        threshold=self.core.OVERLAY_THRESHOLD
        self.compare([
            ('(120){4}1,1,',0.,threshold),
            ('(120){4}1,1,',0.,math.nextafter(threshold,0.)),
            ('(120){4}1,1,',0.,math.nextafter(threshold,math.inf)),
        ])

    def test_tile_boundaries_and_mixed_padding(self):
        chain='1'+''.join('-'+str((3,5,7,1)[i%4]) for i in range(28))+'[1:3]'
        cases=['(120){1920}'+','.join(['1']*130)+',',
               '(120){4}'+'/'.join(['1-3[4:1]']*40)+',,3,',
               '(120){4}'+chain+','+','.join(['3','5','7','1']*4)+',',
               '(120){4}8,']
        self.compare(cases,'cpu')
        if torch.cuda.is_available():self.compare(cases,'cuda')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_native_parity(self):
        self.compare(self.case_table(), 'cuda')
        threshold=self.core.OVERLAY_THRESHOLD
        self.compare([
            ('(120){4}1,1,',0.,threshold),
            ('(120){4}1,1,',0.,math.nextafter(threshold,0.)),
            ('(120){4}1,1,',0.,math.nextafter(threshold,math.inf)),
        ], 'cuda')


if __name__=='__main__':
    unittest.main()
