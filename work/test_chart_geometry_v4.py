import unittest
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
from chart_geometry_v4 import map_key,transform_text,transform_tokens,augment_item,expand_choices
from chart_schema_v3 import parse_object,encode,decode,ALPHABET
from chart_schema_v2 import SHAPES
from generation_contracts import slide_routes

class GeometryTests(unittest.TestCase):
    def test_short_arcs_stay_short_across_half_changes(self):
        from chart_schema_v2 import short_arc_shape
        for start in range(1,9):
            for end in range(1,9):
                if (end-start)%4==0:continue
                symbol=short_arc_shape(start,end)
                for mirror in (False,True):
                    for rotation in range(8):
                        a=map_key(start,rotation,mirror)
                        b=map_key(end,rotation,mirror)
                        expected=short_arc_shape(a,b)
                        self.assertEqual(transform_text(f'{start}{symbol}{end}',rotation,mirror),
                                         f'{a}{expected}{b}')

    def test_arc_starts_track_chains_and_reset_on_star_branches(self):
        chart='(156){4}2>4[8:1]<6[8:1]*<1[4:1],7>8[4:1]/4<5[4:1],'
        expected='(156){4}3<5[8:1]<7[8:1]*>2[4:1],8>1[4:1]/5<6[4:1],'
        self.assertEqual(transform_text(chart,1),expected)
        self.assertEqual(decode(transform_tokens(encode(chart),1)),expected)
        self.assertEqual(transform_text('1>2[8:1]',4),'5<6[8:1]')
        self.assertEqual(transform_text('1>2[8:1]',4,True),'5>4[8:1]')

    def test_exact_resume_can_replay_v1_augmentation(self):
        from chart_geometry_v4 import V1_GEOMETRY
        item=dict(tokens=encode('1>2[8:1],'),prior_phrase=encode('1<4[4:1],'),
                  reference_phrase=encode('2>3[8:1],'),forbidden_tokens=[])
        old=augment_item(item,4,False,policy=V1_GEOMETRY)
        new=augment_item(item,4,False)
        for key,v1,v2 in [('tokens','5>6[8:1],','5<6[8:1],'),
                          ('prior_phrase','5<8[4:1],','5>8[4:1],'),
                          ('reference_phrase','6>7[8:1],','6<7[8:1],')]:
            self.assertEqual(decode(old[key]),v1)
            self.assertEqual(decode(new[key]),v2)
            self.assertEqual(len(old[key]),len(new[key]))

    def test_all_routes_closed_under_all_16_transforms(self):
        for start,shape,end,via in slide_routes():
            text=str(start)+SHAPES[shape]+(str(via) if via else '')+str(end)+'b[8:1]'
            obj=parse_object(text)
            for mirror in (False,True):
                for rotation in range(8):
                    transformed=transform_text(obj['text'],rotation,mirror)
                    parsed=parse_object(transformed)
                    self.assertEqual(parsed['kind'],'slide')
                    inverse=rotation if mirror else -rotation
                    self.assertEqual(transform_text(transformed,inverse,mirror),obj['text'])

    def test_touch_geometry_matches_actual_sensor_vectors(self):
        # Pad uses angles 2*k+1 (A/B) and 2*k (D/E), k=key%8.
        # Reflection fixing A1 has angle transform theta' = 6 - theta.
        for zone in 'ABDE':
            offset=int(zone in 'AB')
            for key in range(1,9):
                for rotation in range(8):
                    actual=(2*(map_key(key,rotation,True,zone)%8)+offset)%16
                    expected=(6-(2*(key%8)+offset)+2*rotation)%16
                    self.assertEqual(actual,expected)
        self.assertEqual(transform_text('1/A1/B1/D1/E1/C',7,True),'8/A8/B8/D1/E1/C')

    def test_durations_bpm_divisions_break_chains_unchanged(self):
        text='(187.5){24}1-5b[8:1]*q8[0.25##1.5],D2f,Ch[384:1],2V46[8:1]-2[4:1],'
        for mirror in (False,True):
            for rotation in range(8):
                transformed=transform_text(text,rotation,mirror)
                self.assertEqual(decode(transform_tokens(encode(text),rotation,mirror)),transformed)
                self.assertIn('(187.5){24}',transformed);self.assertIn('b[8:1]',transformed)
                self.assertIn('[0.25##1.5]',transformed);self.assertIn('Ch[384:1]',transformed)

    def test_joint_context_state_and_counterfactual_constraints(self):
        tokens=encode('(120){4}2,');pos=decode(tokens).index('2',6)
        state=np.zeros((1,24),np.float32);state[0,3]=1;state[0,12]=1;state[0,19]=.3
        item=dict(tokens=tokens,prior_phrase=encode('1h[8:1],'),reference_phrase=encode('D1,'),
                  sustain_state=state,forbidden_tokens=[[pos,ALPHABET.index('1')+3]],plan_target=np.ones((1,12)))
        result=augment_item(item,7,True)
        self.assertIn('7,',decode(result['tokens']));self.assertEqual(decode(result['prior_phrase']),'8h[8:1],')
        self.assertEqual(decode(result['reference_phrase']),'D1,')
        self.assertEqual(result['sustain_state'][0,10],1);self.assertEqual(result['sustain_state'][0,17],1)
        self.assertEqual(result['sustain_state'][0,19],state[0,19])
        self.assertEqual(result['forbidden_tokens'],[[pos,ALPHABET.index('8')+3]])
        self.assertIs(result['plan_target'],item['plan_target'])
        self.assertEqual(decode(item['tokens']),'(120){4}2,')

    def test_variants_keep_donor_identity_and_can_be_rejected_individually(self):
        row=dict(id=12,motif='source-family',song='song',events=[dict(beat='0',objects=['1-5b[8:1]'])])
        choices=expand_choices([(0.,row)],0)
        self.assertEqual(len(choices),3)
        self.assertIs(choices[0][1],row)
        for _,variant in choices[1:]:
            self.assertEqual(variant['motif'],row['motif']);self.assertEqual(variant['source_id'],12)
            self.assertEqual(variant['events'][0]['beat'],'0')
        self.assertEqual(len(expand_choices([(0.,row)],0,{choices[1][1]['id']})),2)

    def test_fit_d8_candidates_and_formatted_export_reach_real_checker(self):
        from generate_mct_v4 import fit_segments,render_fit,screen_fit_choices
        from quality_gate import publish_candidate
        from fractions import Fraction
        text='&first=0\n&inote_5=(120){4}1,3,5,7,1,3,5,7,E\n'
        segments=fit_segments(text,5,None)
        events=[dict(beat=str(Fraction(c['beat'])),bpm=120,objects=[o['text'] for o in c['objects']]) for c in segments[0]['cells']]
        row=dict(id=12,song='fixture',motif='fixture',events=events)
        with tempfile.TemporaryDirectory() as tmp:
            composer=SimpleNamespace(fit_audit_source=text,difficulty=5,level=12,fit_audit_cache={},fit_audit_root=Path(tmp)/'checks')
            prepared={0:(expand_choices([(0.,row)],0),np.zeros(16))}
            screen_fit_choices(composer,segments,prepared,{})
            self.assertEqual(len(prepared[0][0]),3)
            transformed=prepared[0][0][-1][1]
            result=render_fit(text,5,segments,[transformed],12,0)
            config=Path(__file__).with_name('muri-checker.json')
            state=publish_candidate(result,Path(tmp)/'maidata.txt',5,config,contract=dict(event_times=[str(Fraction(c['start'])) for c in segments[0]['cells']]))
            self.assertTrue(state['passed'],state)
            self.assertTrue(state['format_preserved_notes_and_timing'])

if __name__=='__main__':unittest.main()
