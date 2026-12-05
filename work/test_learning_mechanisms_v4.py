import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from chart_schema_v3 import parse_chart,ALPHABET
from context_transformer_v4 import ContextChartTransformer043
from train_syntax_v3 import ModelConfig
from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE,teacher_mix,initialize_weights
from sustain_context_v4 import build_actions,state_at,STATE_WIDTH

def small():return ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)
def inputs():
    return dict(audio=torch.randn(1,32,80),audio_lengths=torch.tensor([32]),global_audio=torch.randn(1,8,80),
                metadata=torch.zeros(1,5),bar_audio=torch.randn(1,3,112),bar_lengths=torch.tensor([3]),
                chart_type=torch.tensor([1]),prior_phrase=torch.zeros(1,0,dtype=torch.long),
                reference_phrase=torch.zeros(1,0,dtype=torch.long),section_roles=torch.tensor([[9,9,10]]),
                sustain_state=torch.ones(1,1,STATE_WIDTH),sustain_lengths=torch.tensor([1]),
                previous={'token':torch.tensor([[1,3,4]])})

class LearningTests(unittest.TestCase):
    def test_muri_columns_map_raw_shorthand_and_multiline_correctly(self):
        from generate_mct_v4 import conflict_segments
        segments=[dict(start_seconds=0,end_seconds=2),dict(start_seconds=2,end_seconds=4),dict(start_seconds=4,end_seconds=6)]
        body='(120){4}12,3,4,5,6,7,8,1,2b,E\n'
        text='&first=0\n&inote_5='+body
        report=dict(affected=dict(line=1,col=body.index('2b')+1))
        self.assertEqual(conflict_segments(report,segments,text,5),{2})
        before,after=body.split('6,',1)
        multiline=before+'6,\n'+after
        report=dict(affected=dict(line=2,col=after.index('2b')+1))
        self.assertEqual(conflict_segments(report,segments,'&first=0\n&inote_5='+multiline,5),{2})

    def test_quality_annotations_bind_content_and_keep_unknown_type(self):
        from quality_weights_v4 import apply_source_quality
        import hashlib
        from chart_schema_v2 import read_text
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);chart=root/'maidata.txt';chart.write_text('&inote_5=(120){4}1,2,E\n',encoding='utf-8')
            digest=hashlib.sha256((str(chart.resolve())+'5'+read_text(chart)).encode('utf-8')).hexdigest()
            labels=dict(schema='mct-quality-v1',charts=[dict(chart=str(chart),difficulty=5,cache_plan_sha256=digest,weight=2.)])
            (root/'mct_quality.json').write_text(json.dumps(labels),encoding='utf-8')
            report=dict(charts=[dict(chart=str(chart),difficulty=5,status='weak',chart_type='unknown')])
            weighted=apply_source_quality(report,root)
            self.assertEqual(weighted['charts'][0]['quality_weight'],2.)
            self.assertEqual(weighted['charts'][0]['chart_type'],'unknown')
            chart.write_text('&inote_5=(120){4}3,4,E\n',encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'过期'):apply_source_quality(report,root)

    def test_plan_reaches_decoder_without_leaking_into_plan_prediction(self):
        torch.manual_seed(7);model=ContextChartTransformer043(small(),ENHANCED_PROFILE).train();x=inputs()
        zero=model(**x,plan_target=torch.zeros(1,3,12),plan_valid=torch.ones(1,3,dtype=torch.bool),plan_teacher_mix=1.)
        one=model(**x,plan_target=torch.ones(1,3,12),plan_valid=torch.ones(1,3,dtype=torch.bool),plan_teacher_mix=1.)
        torch.testing.assert_close(zero['plan'],one['plan'])
        self.assertFalse(torch.equal(zero['token'],one['token']))
        one['token'].square().mean().backward()
        self.assertGreater(float(model.plan_condition[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.sustain_projection.weight.grad.abs().sum()),0.)
        model.eval()
        with self.assertRaises(ValueError):model(**x,plan_target=torch.ones(1,3,12),plan_valid=torch.ones(1,3,dtype=torch.bool))

    def test_legacy_checkpoint_migration_only_initializes_new_modules(self):
        original=ContextChartTransformer043(small())
        upgraded=ContextChartTransformer043(small(),ENHANCED_PROFILE)
        missing=initialize_weights(upgraded,dict(model=original.state_dict()),ENHANCED_PROFILE)
        self.assertTrue(missing)
        torch.testing.assert_close(original.bar_project.weight,upgraded.bar_project.weight)
        with self.assertRaises(ValueError):initialize_weights(original,dict(model=upgraded.state_dict(),learning_profile=ENHANCED_PROFILE),BASE_PROFILE)

    def test_padding_state_does_not_change_output(self):
        model=ContextChartTransformer043(small(),ENHANCED_PROFILE).eval();x=inputs();x['sustain_lengths']=torch.tensor([0])
        with torch.inference_mode():
            first=model(**x)['plan'];x['sustain_state']*=1000;second=model(**x)['plan']
        torch.testing.assert_close(first,second)

    def test_sustain_uses_full_chart_past_and_exact_timing(self):
        text='&first=0\n&inote_5=(120){4}1h[1:2],2,3,4,5,6,7,8,(240)2h[4:2],3,4,5,E\n'
        cells=parse_chart(text,5);actions=build_actions(cells)
        self.assertEqual(state_at(actions,0)[1],0)
        state,count,_=state_at(actions,3)
        self.assertEqual(count,1);self.assertEqual(state[0,3],1)
        # Changing future notes cannot change the boundary's input summary.
        altered=parse_chart(text.replace('2h[4:2]','8h[1:8]'),5)
        np.testing.assert_array_equal(state,state_at(build_actions(altered),3)[0])
        self.assertEqual(state_at(actions,4)[1],0)
        self.assertEqual(state_at(actions,4.25)[1],1)
        self.assertEqual(state_at(actions,4.5)[1],0)

    def test_teacher_mix_finishes_on_prediction_only(self):
        self.assertEqual(teacher_mix(1,15),.5)
        self.assertEqual(teacher_mix(15,15),0.)
        self.assertEqual(teacher_mix(12,15),0.)
        self.assertEqual(teacher_mix(1,1),0.)

    def test_quality_weight_zero_removes_every_gradient_for_that_example(self):
        from context_training_loss import context_loss
        logits=torch.randn(2,3,46,requires_grad=True);plan=torch.rand(2,3,12,requires_grad=True);rhythm=torch.randn(2,3,16,requires_grad=True)
        target=torch.tensor([[3,4,2],[4,5,2]])
        loss,_=context_loss(dict(token=logits,plan=plan,rhythm=rhythm),target,torch.rand(2,3,12),
                           torch.full((2,3,16),1/16),torch.ones(2,3,dtype=torch.bool),quality_weights=torch.tensor([0.,2.]))
        loss.backward()
        self.assertEqual(float(logits.grad[0].abs().sum()),0.)
        self.assertEqual(float(plan.grad[0].abs().sum()),0.)
        self.assertGreater(float(logits.grad[1].abs().sum()),0.)

    def test_untrained_new_modules_rejected_by_generation_loader(self):
        from generate_context_v4 import load_model
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'checkpoint.pt'
            torch.save(dict(schema=ContextChartTransformer043.architecture,alphabet=ALPHABET,learning_profile=ENHANCED_PROFILE,enhanced_updates=0),path)
            with self.assertRaisesRegex(ValueError,'有效训练'):load_model(path,'dx',5,12.,torch.device('cpu'))

class GenerationListTests(unittest.TestCase):
    def test_checkpoints_without_trained_sustain_remain_resume_only(self):
        from unittest.mock import patch
        import mct_v4_dashboard as dashboard
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            folder = base / 'train'
            folder.mkdir()
            item = dict(schema=dashboard.TRANSFORMER_SCHEMA, path=str(folder/'model.pt'),
                        learning_profile=ENHANCED_PROFILE, enhanced_updates=1,
                        sustain_active_windows=0, updates=1, next_epoch=2, next_batch=0)
            with patch.object(dashboard, 'BASE', base), patch('mert_audio.validate_schema'), patch(
                    'checkpoint_store.records', return_value=[item]), patch(
                    'generation_permits.load_checkpoint_permit', return_value=None):
                self.assertEqual(len(dashboard.transformer_checkpoints()), 1)
                self.assertEqual(dashboard.transformer_checkpoints(generation_only=True), [])
                item['sustain_active_windows'] = 1
                self.assertEqual(len(dashboard.transformer_checkpoints(generation_only=True)), 1)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
class EnhancedTrainingTests(unittest.TestCase):
    def test_cuda_migration_save_resume_and_inference(self):
        from dataclasses import asdict
        from test_context_training_integration import TinyDataset
        from v3_worker import train,Reporter
        from checkpoint_store import latest
        from generate_context_v4 import load_model
        from context_objective_version import OBJECTIVE_VERSION, ROLE_OBJECTIVE_VERSION
        class EnhancedDataset(TinyDataset):
            sustain_active_windows=1
            def __getitem__(self,index):
                item=super().__getitem__(index)
                item.update(bar_audio=np.ones((3,112),np.float32),sustain_state=np.ones((1,STATE_WIDTH),np.float32),sustain_length=1,quality_weight=2.)
                return item
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);first=root/'first';first.mkdir();second=root/'second';second.mkdir()
            audit=root/'audit.json';audit.write_text('{"charts":[]}',encoding='utf-8')
            initial=root/'base.pt';cfg=small();base=ContextChartTransformer043(cfg)
            torch.save(dict(schema=base.architecture,alphabet=ALPHABET,model_config=asdict(cfg),
                            model=base.state_dict(),objective_version=ROLE_OBJECTIVE_VERSION),initial)
            config=dict(architecture=base.architecture,catalog_audit=str(audit),batch_size=1,gradient_accumulation=1,
                        epochs=1,learning_rate=.00002,weight_decay=.01,num_workers=0,clip_grad_norm=1.,hours=0,compile=False,
                        init_checkpoint=str(initial),learning_profile=ENHANCED_PROFILE)
            with patch('context_dataset_v4.ContextDataset',EnhancedDataset),patch('train_syntax_v3.ModelConfig',return_value=cfg):
                train(config,root/'cache',first,Reporter(first))
                checkpoint=latest(first);saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
                self.assertEqual(saved['learning_profile'],ENHANCED_PROFILE)
                self.assertEqual(saved['objective_version'],OBJECTIVE_VERSION)
                self.assertGreater(saved['enhanced_updates'],0)
                resume=dict(config,epochs=2,resume=str(checkpoint));resume.pop('init_checkpoint')
                train(resume,root/'cache',second,Reporter(second))
                resumed=torch.load(latest(second),map_location='cpu',weights_only=False)
                self.assertEqual(resumed['teacher_decay_epochs'],1)
                model,provenance=load_model(latest(second),'dx',5,12.,torch.device('cpu'))
                model.set_phrase_context(dict(start='1',bpm=120.),['1h[1:2],'])
                self.assertEqual(model.sustain_length,1)
                self.assertEqual(provenance['learning_profile'],ENHANCED_PROFILE)

if __name__=='__main__':unittest.main()
