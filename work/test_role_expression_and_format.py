import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from context_transformer_v4 import ContextChartTransformer
from model_v2 import ModelConfig
from context_training_loss import role_expression_loss,configuration_token_loss
from plan_context_policy import LEGACY_PLAN_CONTEXT,AUDIO_PLAN_CONTEXT
from chart_text_format import format_checked_chart,signature,cell_indices_at_positions
from chart_schema_v3 import parse_chart,ALPHABET,VOCAB_SIZE


class ExpressiveTests(unittest.TestCase):
    def test_audio_reaches_plan_and_frontend_receives_plan_gradients(self):
        torch.manual_seed(4)
        model=ContextChartTransformer(ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)).eval()
        args=dict(audio=torch.randn(1,20,80),audio_lengths=torch.tensor([20]),global_audio=torch.randn(1,8,80),
                  metadata=torch.zeros(1,5),bar_audio=torch.randn(1,4,80),bar_lengths=torch.tensor([4]),
                  chart_type=torch.tensor([1]),section_roles=torch.tensor([[9,9,10,10]]),
                  prior_phrase=torch.zeros(1,0,dtype=torch.long),reference_phrase=torch.zeros(1,0,dtype=torch.long))
        before=model.encode_context(**args)[2]
        changed=model.encode_context(**dict(args,audio=torch.zeros_like(args['audio'])))[2]
        torch.testing.assert_close(before,changed)  # Reproduce the old missing edge.
        model.plan_context_policy=AUDIO_PLAN_CONTEXT
        before=model.encode_context(**args)[2]
        changed=model.encode_context(**dict(args,audio=torch.zeros_like(args['audio'])))[2]
        self.assertGreater(float((before-changed).detach().abs().max()),1e-5)
        before.square().mean().backward()
        self.assertGreater(float(model.audio_frontend[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.global_proj.weight.grad.abs().sum()),0.)

    def test_same_mean_flat_chorus_is_not_enough(self):
        target=torch.zeros(1,8,12);target[0,4:8,2]=torch.tensor([0.,.1,.3,.4])
        roles=torch.tensor([[9]*4+[10]*4]);valid=torch.ones(1,8,dtype=torch.bool)
        flat=target.clone();flat[0,4:,2]=.2;flat.requires_grad_()
        a,b=role_expression_loss(flat,target,roles,valid)
        self.assertGreater(float(a.detach()),0.);self.assertGreater(float(b.detach()),0.)
        (a+b).backward();self.assertTrue(torch.isfinite(flat.grad).all());self.assertGreater(float(flat.grad.abs().sum()),0.)
        self.assertEqual(float(sum(role_expression_loss(target,target,roles,valid))),0.)
        # Silence/quiet choruses do not receive fabricated intensity targets.
        quiet=torch.zeros_like(target)
        self.assertEqual(float(sum(role_expression_loss(quiet,quiet,roles,valid))),0.)

    def test_role_padding_and_empty_context_do_not_contribute(self):
        target=torch.zeros(1,8,12);pred=torch.rand_like(target,requires_grad=True)
        roles=torch.tensor([[10]*8]);valid=torch.tensor([[1,1,1,1,0,0,0,0]],dtype=torch.bool)
        expected=sum(role_expression_loss(pred,target,roles,valid))
        changed=pred.detach().clone();changed[:,4:]=1000
        torch.testing.assert_close(expected,sum(role_expression_loss(changed,target,roles,valid)))
        empty=sum(role_expression_loss(pred,target,roles,~torch.ones_like(valid)));empty.backward()
        self.assertEqual(float(empty.detach()),0.)

    def test_configuration_supervision_is_only_for_true_markers(self):
        target=torch.tensor([[ALPHABET.index('1')+3,ALPHABET.index('-')+3,0]])
        logits=torch.randn(1,3,VOCAB_SIZE,requires_grad=True)
        loss=configuration_token_loss(logits,target);loss.backward()
        self.assertGreater(float(logits.grad[0,1].abs().sum()),0.)
        self.assertEqual(float(logits.grad[0,0].abs().sum()),0.)
        self.assertEqual(float(logits.grad[0,2].abs().sum()),0.)

    def test_chart_end_is_not_a_touch_configuration_target(self):
        from chart_schema_v3 import encode
        ids=encode('(120){4}E8,1,E')
        target=torch.tensor([ids])
        for distinguish in (True,False):
            logits=torch.zeros(1,len(ids),VOCAB_SIZE,requires_grad=True)
            configuration_token_loss(logits,target,distinguish_touch_end=distinguish).backward()
            e_grad=logits.grad[0,target[0].eq(ALPHABET.index('E')+3)].abs().sum(-1)
            self.assertGreater(e_grad[0].item(),0)
            self.assertEqual(e_grad[1].item()>0,not distinguish)

    def test_new_plan_is_not_blended_back_into_old_baseline(self):
        from generate_mct_v4 import TransformerProfile
        profile=object.__new__(TransformerProfile);profile.plan=np.full((4,12),.2,np.float32)
        profile.song_mean=profile.plan.mean(0);profile.offset=0.;profile.bpm=120.;profile.bar_intervals=None
        profile.model=SimpleNamespace(plan_context_policy=AUDIO_PLAN_CONTEXT)
        one=profile.blend(np.zeros(16,np.float32),0,2,120)
        other=profile.blend(np.ones(16,np.float32)*3,0,2,120)
        np.testing.assert_allclose(one[:11],other[:11])
        profile.model.plan_context_policy=LEGACY_PLAN_CONTEXT
        self.assertNotEqual(profile.blend(np.zeros(16,np.float32),0,2,120)[0],profile.blend(np.ones(16,np.float32),0,2,120)[0])


class FormattingTests(unittest.TestCase):
    def test_audio_bar_layout_uses_one_grid_and_preserves_the_accepted_clock(self):
        from chart_text_format import AUDIO_BAR_FORMAT_VERSION,event_signature,format_chart

        text=('&first=1.5952\n&inote_6=(150){12}1,{24}6,{8}8,{4}4/8,{12}2/3,'
              '{24}1,{12}8,{24}6/7,{12}5,{24}4,{8}3/7,{4}2,3,4,5,E\n')
        formatted,version=format_chart(text,6,audio_bar_grid=True)
        self.assertEqual(version,AUDIO_BAR_FORMAT_VERSION)
        self.assertIn('(150){24}\n    1,,6,8,,,4/8,,,,,,2/3,,1,8,,6/7,5,,4,3/7,,,',formatted)
        self.assertIn('\n    {4}2,3,4,5,\n',formatted)
        self.assertEqual(event_signature(parse_chart(text,6)),event_signature(parse_chart(formatted,6)))
        self.assertEqual((formatted,version),format_chart(formatted,6,audio_bar_grid=True))

    def test_variable_bpm_holds_branches_and_metadata_are_preserved(self):
        text='&title=测试曲\n&first=-0.125\n&inote_4=(120){4}1,2,E\n&inote_5=(120){4}1h,2-6b[8:1]*-5[8:1],C1f,4,(180){12}1,2,3,4,5,6,7,8,1,2,3,4,E\n'
        formatted=format_checked_chart(text,5)
        self.assertEqual(signature(parse_chart(text,5)),signature(parse_chart(formatted,5)))
        self.assertIn('&title=测试曲\n',formatted);self.assertIn('&inote_4=(120){4}1,2,E\n',formatted)
        self.assertIn('h[384:1]',formatted);self.assertIn('-6b[8:1]',formatted)
        self.assertIn('\n    ',formatted)
        self.assertEqual(formatted,format_checked_chart(formatted,5))

    def test_bar_lines_and_four_bar_phrase_spacing(self):
        text='&inote_5=(120){4}'+','.join(['1','2','3','4']*8)+',E\n'
        formatted=format_checked_chart(text,5)
        self.assertEqual(formatted.count('    1,2,3,4,'),8)
        self.assertIn('1,2,3,4,\n\n    1,2,3,4,',formatted)
        self.assertNotIn('(120){4}(120)',formatted)
        repetitive='&inote_5=(120){4}1,{4}2,{4}3,(120){4}4,E\n'
        clean=format_checked_chart(repetitive,5)
        self.assertEqual(clean.count('{4}'),1)
        self.assertEqual(clean.count('(120)'),1)

    def test_formatted_checker_columns_target_right_segment(self):
        from generate_mct_v4 import conflict_segments
        from generate_syntax_v3 import conflict_starts
        text='&first=0\n&inote_5=(120){4}1,2,3,4,5,6,7,8,2b,E\n'
        formatted=format_checked_chart(text,5);body=formatted.split('&inote_5=',1)[1]
        for number,line in enumerate(body.splitlines(),1):
            if '2b' in line:position=(number,line.index('2b')+1)
        cells=parse_chart(formatted,5)
        self.assertEqual(cell_indices_at_positions(formatted,5,[position]),{8})
        report=dict(line=position[0],col=position[1])
        segments=[dict(start_seconds=0,end_seconds=2),dict(start_seconds=2,end_seconds=4),dict(start_seconds=4,end_seconds=6)]
        self.assertEqual(conflict_segments(report,segments,formatted,5),{2})
        self.assertIn(cells[8]['start'],conflict_starts(text,5,[report]))

    def test_gate_hash_and_receipt_bind_formatted_bytes(self):
        from quality_gate import publish_candidate
        from generation_permits import write_publication_receipt,verify_publication
        config=Path(__file__).with_name('muri-checker.json')
        text='&title=排版校验\n&first=0\n&inote_5=(120){4}1,3,5,7,1,3,5,7,E\n'
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'maidata.txt'
            state=publish_candidate(text,out,5,config)
            self.assertTrue(state['passed'],state)
            self.assertTrue(state['format_preserved_notes_and_timing'])
            self.assertIn('\n    ',out.read_text(encoding='utf-8'))
            audio=Path(tmp)/'track.mp3';audio.write_bytes(b'fixture-audio-for-receipt')
            write_publication_receipt(out,audio,state['report'],{},None,mode='audio',chart_type='dx')
            self.assertTrue(verify_publication(out))


if __name__=='__main__':unittest.main()
