import unittest
from fractions import Fraction
from chart_schema_v3 import *

class SyntaxTests(unittest.TestCase):
    def test_caret_all_64_endpoint_pairs(self):
        # Construct expectations from fixed legal targets for each start to
        # avoid treating ^ as a globally fixed < or > direction.
        clockwise={1:'>',2:'>',3:'<',4:'<',5:'<',6:'<',7:'>',8:'>'}
        for start in range(1,9):
            for end in range(1,9):
                token=f'{start}^{end}[4:1]'
                distance=(end-start)%8
                if distance in (0,4):
                    with self.assertRaisesRegex(ValueError,f'Invalid caret route: {start}\\^{end}'):
                        parse_object(token)
                else:
                    shape=clockwise[start] if distance<4 else ('<' if clockwise[start]=='>' else '>')
                    self.assertEqual(parse_object(token),parse_object(f'{start}{shape}{end}[4:1]'))
    def test_caret_branches_and_chain_preserve_timing(self):
        self.assertEqual(parse_object('1^3[4:1]*^7[8:1]'),parse_object('1>3[4:1]*<7[8:1]'))
        self.assertEqual(parse_object('1^3[4:1]^5[8:1]'),parse_object('1>3[4:1]<5[8:1]'))
    def test_user_short_hold_policy(self):
        for source,expected in [('1h','1h[384:1]'),('1bh','1bh[384:1]'),('Ch','Ch[384:1]'),('C2fh','Cfh[384:1]'),('1hx','1xh[384:1]')]:
            self.assertEqual(parse_object(source)['text'],expected)
        self.assertEqual(parse_object('1h[8:1]')['text'],'1h[8:1]')
    def test_explicit_zero_hold_is_preserved_not_arbitrary_length(self):
        for source in ('1bh[1:0]','Ch[1:0]'):
            self.assertEqual(parse_object(source)['text'],source)
        with self.assertRaises(ValueError):parse_object('1-5[1:0]')
        with self.assertRaises(ValueError):parse_object('1h[0:1]')
    def test_center_firework(self):
        for source in ('C1fh[1:1]','C2hf[1:1]','Cfh[1:1]'):
            obj=parse_object(source)
            self.assertEqual(obj['text'],'Cfh[1:1]')
            self.assertTrue(obj['firework'])
            self.assertEqual(decode(encode(obj['text'])),obj['text'])
        self.assertEqual(parse_object('C2')['text'],'C')
    def test_branch_chain_and_break(self):
        self.assertEqual(parse_object('1b-4q7b[2:1]*-6b[4:1]'),
                         parse_object('1b-4q7[2:1]b*-6[4:1]b'))
        obj=parse_object('1bx-4q7-2[1:2]b*-6[3##160#8:3]')
        self.assertEqual(len(obj['branches']),2)
        self.assertEqual(obj['branches'][0]['timing_mode'],'total')
        self.assertEqual([s['start'] for s in obj['branches'][0]['segments']],[1,4,7])
        self.assertTrue(obj['head_break']);self.assertTrue(obj['branches'][0]['break_slide'])
        self.assertFalse(obj['branches'][1]['break_slide'])
        self.assertIn('-2b[1:2]',obj['text'])
        self.assertNotIn('[1:2]b',obj['text'])
        self.assertEqual(parse_object('1-5b[8:1]')['text'],'1-5b[8:1]')
        self.assertEqual(parse_object('1-5[8:1]b')['text'],'1-5b[8:1]')
        self.assertEqual(parse_object(obj['text']),obj)
        self.assertEqual(parse_object('1-4[2:1]q7[2:1]-2[1:1]')['branches'][0]['timing_mode'],'per_segment')
    def test_no_truncation_or_quantization(self):
        self.assertEqual(parse_chart('&first=9\n&first_5=0.125\n&inote_5=(120){4}1,E',5)[0]['start'],'1/8')
        cells=parse_chart('&inote_5=(188){7.5}1/2/3/4/C1fh[4:15],{#0.35}1hx[160#8:3],E',5)
        self.assertEqual(len(cells[0]['objects']),5)
        self.assertEqual(Fraction(cells[0]['end']),Fraction(240)/188/Fraction('7.5'))
        self.assertEqual(Fraction(cells[1]['end'])-Fraction(cells[1]['start']),Fraction('0.35'))
        text=''.join(w['text'] for w in training_windows(cells))
        self.assertIn('Cfh[4:15]',text);self.assertIn('1xh[160#8:3]',text)
    def test_excluded_and_invalid(self):
        for text in ('1$','1$$','1@-5[4:1]','1!-5[4:1]','1?-5[4:1]'):
            with self.assertRaises(ExcludedSyntax): parse_object(text)
        for text in ('1-4[4:1]q7-2[4:1]','1-4q7[4:1]-2[4:1]','1^5[4:1]','2w5[4:1]','C1ff'):
            with self.assertRaises(ValueError): parse_object(text)
    def test_window_roundtrip(self):
        source='&first=0.25\n&inote_5=(120){4}'+('C2f/1-4[4:1]*-6[4:1],,1-4q7[2:1],'*10)+'E'
        cells=parse_chart(source,5)
        restored=[]
        for w in training_windows(cells,max_tokens=128,seconds=2):
            self.assertEqual(decode(w['tokens']),w['text'])
            recovered=parse_chart('&first='+str(float(Fraction(w['start'])))+'\n&inote_5='+w['text'],5)
            restored.extend([o for c in recovered for o in c['objects']])
        self.assertEqual(restored,[o for c in cells for o in c['objects']])

if __name__=='__main__': unittest.main()
