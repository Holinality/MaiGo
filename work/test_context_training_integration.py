"""Bounded CUDA train/validate/checkpoint test with synthetic data and tiny model."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from model_v2 import ModelConfig
from v3_worker import train, Reporter, StopJob
from checkpoint_store import latest
from context_objective_version import (ARTICULATION_DISTRIBUTION_OBJECTIVE, OBJECTIVE_VERSION,
                                       ROLE_OBJECTIVE_VERSION, SAMPLE_QUALITY_OBJECTIVE, TOUCH_ZONE_OBJECTIVE)

class TinyDataset:
    def __init__(self,cache,split,*args):self.split=split;self.records=[dict(audio_sha256='fixture-song')]
    def __len__(self):return 1
    def sample_weights(self):return [1.]
    def prepare_hand_flow(self):
        self.hand_flow = True
    def prepare_hand_reach(self, *, tempo=False):
        self.tempo=tempo
        return dict(windows=0,pairs=0,cross_window_pairs=0)
    def prepare_fixed_clock(self):
        return dict(negatives=0, skipped_charts=0)
    def prepare_score_training(self, feedback=None, **kwargs):
        if self.split != 'train':
            raise AssertionError('validation must remain unweighted')
        return dict(policy='fixture-score-feedback', feedback=feedback)
    def __getitem__(self,index):
        item = dict(tokens=[3,4,5,2],forbidden_tokens=[],audio=np.ones((16,80),np.float32),
                    global_audio=np.ones((8,80),np.float32),metadata=[.5,.5,.5,.5,.5],
                    bar_audio=np.ones((3,80),np.float32),plan_target=np.ones((3,12),np.float32),
                    rhythm_target=np.full((3,16),1/16,np.float32),plan_valid=np.ones(3,np.bool_),
                    section_roles=np.array([9,10,10],np.int64),
                    chart_type=1,prior_phrase=[3,4],reference_phrase=[5,6],
                    target_prefix=1 if self.split=='train' else 0)
        if getattr(self,'hand_flow',False):
            item.update(hand_flow_positions=[1],hand_flow_boundary=[2])
        if getattr(self,'tempo',False):
            item['tempo_examples']=[(2,'1',1.,0)]
        return item

@unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
class TrainTests(unittest.TestCase):
    def test_single_window_training_preserves_quality_in_optimizer_gradient(self):
        class WeightedDataset(TinyDataset):
            weight=.5
            def __getitem__(self,index):
                item=super().__getitem__(index)
                if self.split=='train':item['quality_weight']=self.weight
                return item

        norms=[]
        clip_grad_norm=torch.nn.utils.clip_grad_norm_
        def record_norm(*args,**kwargs):
            norm=clip_grad_norm(*args,**kwargs)
            norms.append(norm.item())
            return norm

        small=ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)
        with tempfile.TemporaryDirectory(prefix='mct-context-quality-') as directory:
            root=Path(directory)
            audit=root/'audit.json';audit.write_text('{}',encoding='utf-8')
            config=dict(architecture='mct-context-event-transformer-0.4.1-semantic',catalog_audit=str(audit),
                        batch_size=1,gradient_accumulation=1,epochs=1,learning_rate=.0002,weight_decay=.01,
                        num_workers=0,clip_grad_norm=1.,hours=0,compile=False)
            with patch('context_dataset_v4.ContextDataset',WeightedDataset),patch(
                    'train_syntax_v3.ModelConfig',return_value=small),patch(
                    'torch.nn.utils.clip_grad_norm_',side_effect=record_norm):
                for weight in (.5,2.):
                    WeightedDataset.weight=weight
                    output=root/str(weight);output.mkdir()
                    train(config,root/'cache',output,Reporter(output))
        self.assertEqual(len(norms),2)
        self.assertGreater(norms[0],0)
        self.assertAlmostEqual(norms[1]/norms[0],4.,places=4)

    def test_resume_pending_validation_without_retraining_or_losing_patience(self):
        from checkpoint_store import read, records
        class StopBeforeValidation(Reporter):
            def control(self):
                super().control()
                if self.last.get('checkpoint'):
                    raise StopJob()

        config=dict(architecture='mct-context-event-transformer-0.4.1-semantic',batch_size=1,
                    gradient_accumulation=1,epochs=3,learning_rate=.0002,weight_decay=.01,
                    num_workers=0,clip_grad_norm=1.,hours=0,compile=False,early_stopping_patience=2)
        small=ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)
        from training_schedule import validation_decision as decide
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            audit=root/'audit.json';audit.write_text('{}',encoding='utf-8')
            config['catalog_audit']=str(audit)
            for name in ('stopped','continued','last'):
                (root/name).mkdir()
            with patch('context_dataset_v4.ContextDataset',TinyDataset),patch('train_syntax_v3.ModelConfig',return_value=small),patch(
                    'training_schedule.validation_decision',side_effect=lambda score,best,bad,patience: decide(1.,best,bad,patience)):
                with self.assertRaises(StopJob):
                    train(config,root/'cache',root/'stopped',StopBeforeValidation(root/'stopped'))
                cursor=records(root/'stopped')[0]
                self.assertEqual((cursor['next_epoch'],cursor['next_batch'],cursor['updates']),(1,1,1))
                middle=root/'continued'
                train(dict(config,epochs=2,resume=cursor['path']),root/'cache',middle,Reporter(middle))
                rows=[json.loads(line) for line in (middle/'history.jsonl').read_text().splitlines()]
                self.assertEqual([r['epoch'] for r in rows],[1,2])
                saved=latest(middle)
                sidecar=read(saved.with_suffix('.json'))
                self.assertEqual((sidecar['updates'],sidecar['validation_state']['bad_validation_epochs']),(2,1))
                last=root/'last'
                train(dict(config,epochs=6,resume=str(saved)),root/'cache',last,Reporter(last))
                result=read(last/'progress.json')
                self.assertEqual((result['epoch'],result['bad_validation_epochs'],result['updates']),(3,2,3))

    def test_time_limit_saves_at_an_optimizer_boundary(self):
        class TwoWindows(TinyDataset):
            def __init__(self, *args):
                super().__init__(*args)
                self.records.append(dict(audio_sha256='second-song'))
            def __len__(self):
                return 2

        class LimitAfterFirstStep(Reporter):
            def update(self, **data):
                super().update(**data)
                if data.get('stage') == 'train' and data.get('updates') == 1:
                    self.started -= 3601

        config = dict(architecture='mct-context-event-transformer-0.4.1-semantic',
                      batch_size=1, gradient_accumulation=1, epochs=2, learning_rate=.0002,
                      weight_decay=.01, num_workers=0, clip_grad_norm=1., hours=1, compile=False)
        small = ModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1, dim_ff=64)
        with tempfile.TemporaryDirectory(prefix='mct-deadline-') as directory:
            root = Path(directory)
            audit = root / 'audit.json'
            audit.write_text('{}', encoding='utf-8')
            config['catalog_audit'] = str(audit)
            with patch('context_dataset_v4.ContextDataset', TwoWindows), patch(
                    'train_syntax_v3.ModelConfig', return_value=small):
                with self.assertRaisesRegex(StopJob, '已达到训练时限'):
                    train(config, root/'cache', root, LimitAfterFirstStep(root))
            saved = torch.load(latest(root), map_location='cpu', weights_only=False)
            self.assertEqual((saved['updates'], saved['next_epoch'], saved['next_batch']), (1, 1, 1))

    def test_train_validate_checkpoint_and_resume(self):
        config=dict(architecture='mct-context-event-transformer-0.4.1-semantic',catalog_audit='fixture',
                    batch_size=1,gradient_accumulation=1,epochs=1,learning_rate=.0002,weight_decay=.01,
                    num_workers=0,clip_grad_norm=1.,hours=0,compile=False)
        small=ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)
        with tempfile.TemporaryDirectory(prefix='mct-context-test-') as directory:
            root=Path(directory);first=root/'first';first.mkdir();second=root/'second';second.mkdir()
            audit=root/'audit.json';audit.write_text('{}',encoding='utf-8');config['catalog_audit']=str(audit)
            with patch('context_dataset_v4.ContextDataset',TinyDataset),patch('train_syntax_v3.ModelConfig',return_value=small):
                train(config,root/'cache',first,Reporter(first))
                saved=torch.load(latest(first),map_location='cpu',weights_only=False)
                self.assertEqual(saved['schema'],config['architecture'])
                self.assertEqual(saved['objective_version'],OBJECTIVE_VERSION)
                progress=json.loads((first/'progress.json').read_text(encoding='utf-8'))
                self.assertEqual(progress['objective_version'],OBJECTIVE_VERSION)
                self.assertIn('phrase_articulation',progress['loss_parts'])
                self.assertIn('articulation_allocation',progress['loss_parts'])
                self.assertGreater(progress['loss_parts']['hand_geometry'],0)
                self.assertGreater(progress['loss_parts']['tempo_hand'],0)
                self.assertGreater(progress['validation_tempo_loss'],0)
                self.assertIn('validation_token_loss',progress)
                best=json.loads((first/'best.json').read_text(encoding='utf-8'))
                self.assertEqual(Path(best['checkpoint']),latest(first))
                self.assertEqual(best['best_epoch'],1)
                self.assertFalse(saved['generation_validated'])
                self.assertEqual(saved['next_epoch'],2)
                self.assertFalse((first/'ready.json').exists())
                with patch('quality_score_training.collect_generation_feedback',
                           side_effect=AssertionError('resume must use frozen score feedback')):
                    train(dict(config,epochs=2,resume=str(latest(first))),root/'cache',second,Reporter(second))
                resumed=torch.load(latest(second),map_location='cpu',weights_only=False)
                self.assertEqual(resumed['next_epoch'],3)
                self.assertGreater(resumed['updates'],saved['updates'])
                self.assertEqual(resumed['objective_version'],OBJECTIVE_VERSION)
                self.assertEqual(resumed['score_training'],saved['score_training'])

                prior=root/'distribution-prior.pt'
                torch.save({**saved,'objective_version':ARTICULATION_DISTRIBUTION_OBJECTIVE},prior)
                prior.with_suffix('.json').write_bytes(latest(first).with_suffix('.json').read_bytes())
                resumed_prior=root/'distribution-resume';resumed_prior.mkdir()
                with patch('quality_score_training.collect_generation_feedback',
                           side_effect=AssertionError('prior objective must use frozen score feedback')):
                    train(dict(config,epochs=2,resume=str(prior),objective_version=ARTICULATION_DISTRIBUTION_OBJECTIVE),
                          root/'cache',resumed_prior,Reporter(resumed_prior))
                prior_saved=torch.load(latest(resumed_prior),map_location='cpu',weights_only=False)
                self.assertEqual(prior_saved['objective_version'],ARTICULATION_DISTRIBUTION_OBJECTIVE)
                self.assertEqual(prior_saved['score_training'],saved['score_training'])
                prior_progress=json.loads((resumed_prior/'progress.json').read_text(encoding='utf-8'))
                self.assertEqual(prior_progress['loss_basis'],'tokens')
                self.assertIn('articulation_allocation',prior_progress['loss_parts'])

                sample_prior=root/'sample-prior.pt'
                torch.save({**saved,'objective_version':SAMPLE_QUALITY_OBJECTIVE},sample_prior)
                sample_prior.with_suffix('.json').write_bytes(latest(first).with_suffix('.json').read_bytes())
                resumed_sample=root/'sample-resume';resumed_sample.mkdir()
                with patch('quality_score_training.collect_generation_feedback',
                           side_effect=AssertionError('sample-quality objective must use frozen score feedback')):
                    train(dict(config,epochs=2,resume=str(sample_prior),objective_version=SAMPLE_QUALITY_OBJECTIVE),
                          root/'cache',resumed_sample,Reporter(resumed_sample))
                sample_progress=json.loads((resumed_sample/'progress.json').read_text(encoding='utf-8'))
                self.assertEqual(sample_progress['loss_basis'],'chart_windows')
                self.assertEqual(sample_progress['objective_version'],SAMPLE_QUALITY_OBJECTIVE)
                self.assertNotIn('hand_reach',sample_progress['loss_parts'])

                old = root/'old.pt'
                torch.save({**saved, 'objective_version': ROLE_OBJECTIVE_VERSION}, old)
                old.with_suffix('.json').write_bytes(latest(first).with_suffix('.json').read_bytes())
                third=root/'third';third.mkdir()
                train(dict(config,epochs=2,resume=str(old),objective_version=ROLE_OBJECTIVE_VERSION),
                      root/'cache',third,Reporter(third))
                legacy=torch.load(latest(third),map_location='cpu',weights_only=False)
                progress=json.loads((third/'progress.json').read_text(encoding='utf-8'))
                self.assertEqual(legacy['objective_version'],ROLE_OBJECTIVE_VERSION)
                self.assertEqual(progress['objective_version'],ROLE_OBJECTIVE_VERSION)
                self.assertNotIn('phrase_articulation',progress['loss_parts'])
                self.assertNotIn('hand_geometry',progress['loss_parts'])

                touch = root/'touch.pt'
                torch.save({**saved, 'objective_version': TOUCH_ZONE_OBJECTIVE}, touch)
                touch.with_suffix('.json').write_bytes(latest(first).with_suffix('.json').read_bytes())
                resumed_touch=root/'touch-resume';resumed_touch.mkdir()
                train(dict(config,epochs=2,resume=str(touch),objective_version=TOUCH_ZONE_OBJECTIVE),
                      root/'cache',resumed_touch,Reporter(resumed_touch))
                progress=json.loads((resumed_touch/'progress.json').read_text(encoding='utf-8'))
                self.assertEqual(progress['objective_version'],TOUCH_ZONE_OBJECTIVE)
                self.assertNotIn('articulation_allocation',progress['loss_parts'])

                adapted=root/'touch-finetune';adapted.mkdir()
                train(dict(config,init_checkpoint=str(touch)),
                      root/'cache',adapted,Reporter(adapted))
                progress=json.loads((adapted/'progress.json').read_text(encoding='utf-8'))
                checkpoint=torch.load(latest(adapted),map_location='cpu',weights_only=False)
                self.assertEqual(progress['objective_version'],OBJECTIVE_VERSION)
                self.assertIn('articulation_allocation',progress['loss_parts'])
                self.assertEqual(checkpoint['initialized_from'],str(touch))

if __name__=='__main__':unittest.main()
