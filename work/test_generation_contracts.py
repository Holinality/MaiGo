import ast
from fractions import Fraction
from pathlib import Path
import unittest
from chart_schema_v2 import *
from generation_contracts import canonicalize, exact_grid, fit_spans, slide_routes

# Exercise the actual pure renderer without requiring a CUDA/PyTorch runtime.
tree = ast.parse(Path(__file__).with_name('generate_transformer_v2.py').read_text(encoding='utf-8'))
selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ('duration_text','object_text','render')]
exec(compile(ast.Module(body=selected, type_ignores=[]), '<renderer-under-test>', 'exec'))


def row(key=1):
    value = dict.fromkeys(FIELD_SIZES, 0)
    value.update(slot_count=1, kind_0=KINDS.index('tap'), key_0=key)
    return value


class Contracts(unittest.TestCase):
    def test_exact_grid_all_ticks(self):
        for ticks in ([0,6,12,18,24], [0,4,8,12], [0,3,6,9], [1,2,7,383,384,385]):
            text = render([(tick,row()) for tick in ticks],188,'test',12,5)
            parsed, _ = parse_compound_events(text,5)
            self.assertEqual(ticks,[e['tick'] for e in parsed])

    def test_reject_duplicate_tick(self):
        with self.assertRaises(ValueError):
            render([(0,row()),(0,row(2))],188,'test',12,5)

    def test_tempo_and_first_preserved(self):
        text = render([(0,row()),(384,row())],120,'test',12,5,1.25,[(0,120),(384,180)])
        _, meta = parse_compound_events(text,5)
        self.assertEqual(meta['bpm_changes'],[(0,120),(384,180)])
        self.assertEqual(field(text,'first'),'1.25')

    def test_unused_heads_are_zero(self):
        value = {name:size-1 for name,size in FIELD_SIZES.items()}
        value.update(slot_count=1,stop=0,kind_0=KINDS.index('tap'),key_0=3)
        cleaned = canonicalize(value)
        self.assertEqual(cleaned['key_0'],3)
        for name in FIELD_SIZES:
            if name.endswith(('_1','_2')) or name in ('shape_0','end_0','wait_0','zone_0','duration_0'):
                self.assertEqual(cleaned[name],0,name)

    def test_windows_own_each_tick_once(self):
        ticks = [0,12,3839,3840,7679,7680,20000]
        spans = list(fit_spans(ticks))
        self.assertEqual(ticks,[t for _,_,owned in spans for t in owned])
        self.assertEqual(spans[1][0],3840)
        self.assertTrue(all(end-start==7680 for start,end,_ in spans))

    def test_exported_slide_wait(self):
        value=row();value.update(kind_0=KINDS.index('slide'),shape_0=SHAPES.index('-'),
                                end_0=5,duration_0=DURATIONS.index(Fraction(1,2)),
                                wait_0=DURATIONS.index(Fraction(1,2)))
        self.assertEqual(object_text(value,0,120),'1-5[0.25##8:1]')

    def test_parser_preserves_wait_and_seconds(self):
        self.assertEqual(note_timing('1-5[0.25##0.5]',120),(Fraction(1,2),Fraction(1)))
        self.assertEqual(note_timing('1-5[240#4:1]',120),(Fraction(1,2),Fraction(1,2)))
        self.assertEqual(note_timing('1h[#0.25]',120)[1],Fraction(1,2))
        self.assertEqual(parse_component('1-5[0##8:1]',120)['wait'],0)

    def test_parser_keeps_compact_double_and_inline_comment(self):
        events,_ = parse_compound_events('&inote_5=(120){4}12,||comment\n3,4,E',5)
        self.assertEqual([e['tick'] for e in events],[0,96,192])
        self.assertEqual(len(events[0]['slots']),2)

    def test_parser_rejects_lossy_labels(self):
        for note in ['1^5[4:1]','1-5[4:1]*-7[4:1]','1garbage','B']:
            with self.assertRaises(ValueError): parse_component(note)
        with self.assertRaises(ValueError):
            parse_compound_events('&inote_5=(120){4}1234,E',5)

    def test_external_gate_rejects_real_muri(self):
        from tempfile import TemporaryDirectory
        from quality_gate import publish_candidate
        with TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            text='&first=0\n&inote_5=(120){4}1h[4:4]/1,1,1,1,E\n'
            result=publish_candidate(text,output,5,Path(__file__).with_name('muri-checker.json'))
            self.assertFalse(result['passed'])
            self.assertEqual(result['playability'],'rejected')
            self.assertFalse(output.exists())
            self.assertTrue(result['static_count']>0)

    def test_external_gate_accepts_simple_valid_chart(self):
        from tempfile import TemporaryDirectory
        from quality_gate import publish_candidate
        with TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            result=publish_candidate('&inote_5=(120){4}1,,,2,,,E\n',output,5,
                                     Path(__file__).with_name('muri-checker.json'))
            self.assertTrue(result['passed'],result)
            self.assertTrue(output.exists())

    def test_checker_missing_never_passes(self):
        from tempfile import TemporaryDirectory
        from quality_gate import publish_candidate
        with TemporaryDirectory() as directory:
            output=Path(directory)/'maidata.txt'
            result=publish_candidate('&inote_5=(120){4}1,E\n',output,5,Path(directory)/'missing.json')
            self.assertFalse(result['passed'])
            self.assertFalse(output.exists())

    def test_route_catalog_preserves_legal_circles_and_rejects_bad_wifi(self):
        self.assertIn((1,SHAPES.index('<'),1,0),slide_routes())
        self.assertIn((1,SHAPES.index('V'),5,3),slide_routes())
        self.assertNotIn((2,SHAPES.index('w'),5,0),slide_routes())
        self.assertNotIn((1,SHAPES.index('v'),5,0),slide_routes())
        self.assertEqual(len(slide_routes()),560)

    def test_exported_routes_reparse_without_loss(self):
        for key,shape,end,via in slide_routes():
            value=row(key);value.update(kind_0=KINDS.index('slide'),shape_0=shape,end_0=end,via_0=via,
                                       duration_0=DURATIONS.index(Fraction(1)),wait_0=DURATIONS.index(Fraction(1)))
            token=object_text(value,0,120)
            parsed=parse_component(token,120)
            self.assertEqual((parsed['key'],parsed['shape'],parsed['end'],parsed['via']),(key,shape,end,via))

if __name__=='__main__': unittest.main()
