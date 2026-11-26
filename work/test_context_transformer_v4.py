import unittest
import torch
from context_transformer_v4 import ContextChartTransformer,ContextChartTransformer060,MERTModelConfig
from model_v2 import ModelConfig

class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)
        self.model = ContextChartTransformer(ModelConfig(d_model=32, nhead=4, encoder_layers=1,
            decoder_layers=1, dim_ff=64, dropout=0)).eval()
        self.inputs = dict(audio=torch.randn(2,16,80),audio_lengths=torch.tensor([16,12]),
            global_audio=torch.randn(2,8,80),metadata=torch.randn(2,5),
            previous={'token':torch.full((2,5),3)},bar_audio=torch.randn(2,4,80),
            bar_lengths=torch.tensor([4,2]),chart_type=torch.tensor([0,1]),
            section_roles=torch.tensor([[9,9,10,10],[3,10,0,0]]),
            prior_phrase=torch.tensor([[4,5,6],[5,6,0]]), reference_phrase=torch.tensor([[7,8,9],[8,9,0]]))

    def test_all_conditions_reach_event_predictions(self):
        outputs=self.model(**self.inputs)
        baseline=outputs['token']
        for field in ('audio','prior_phrase','reference_phrase','chart_type','section_roles'):
            changed=dict(self.inputs)
            changed[field]=torch.zeros_like(changed[field]) if field!='chart_type' else 1-changed[field]
            altered=self.model(**changed)
            self.assertGreater(float((baseline-altered['token']).detach().abs().max()),1e-6,field)
            if field!='audio':
                self.assertGreater(float((outputs['plan']-altered['plan']).detach().abs().max()),1e-6,field)
        baseline.square().mean().backward()
        for p in (self.model.phrase_encoder.layers[0].linear1.weight,
                  self.model.chart_type_embedding.weight,self.model.section_role_embedding.weight,
                  self.model.audio_frontend[0].weight):
            self.assertGreater(float(p.grad.abs().sum()),0)

    def test_empty_context_is_finite(self):
        changed=dict(self.inputs,prior_phrase=torch.zeros(2,0,dtype=torch.long),reference_phrase=torch.zeros(2,0,dtype=torch.long))
        self.assertTrue(torch.isfinite(self.model(**changed)['token']).all())

    def test_unknown_type_trains_without_changing_checkpoint_shape(self):
        self.assertEqual(self.model.chart_type_embedding.weight.shape[0],2)
        changed=dict(self.inputs,chart_type=torch.tensor([2,2]))
        output=self.model(**changed)
        self.assertTrue(torch.isfinite(output['token']).all())
        output['token'].square().mean().backward()
        self.assertGreater(float(self.model.audio_frontend[0].weight.grad.abs().sum()),0)

    def test_invalid_type_rejected(self):
        with self.assertRaises(ValueError):
            self.model(**dict(self.inputs,chart_type=torch.tensor([-1,1])))

    def test_causal_decoder(self):
        first=self.model(**self.inputs)['token']
        previous=self.inputs['previous']['token'].clone();previous[:,3:]=9
        second=self.model(**dict(self.inputs,previous={'token':previous}))['token']
        self.assertTrue(torch.allclose(first[:,:3],second[:,:3],atol=1e-6))

    def test_mert_stream_changes_token_and_plan_and_receives_gradient(self):
        cfg=MERTModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,
                            dim_ff=64,dropout=0,mert_features=1024)
        model=ContextChartTransformer060(cfg).train()
        base=dict(audio=torch.randn(1,16,80),audio_lengths=torch.tensor([16]),
                  global_audio=torch.randn(1,8,80),metadata=torch.randn(1,5),
                  previous={'token':torch.full((1,5),3)},bar_audio=torch.randn(1,4,112),
                  bar_lengths=torch.tensor([4]),chart_type=torch.tensor([1]),
                  section_roles=torch.tensor([[9,9,10,10]]),
                  prior_phrase=torch.zeros(1,0,dtype=torch.long),
                  reference_phrase=torch.zeros(1,0,dtype=torch.long),
                  mert_audio=torch.randn(1,10,1024),mert_lengths=torch.tensor([10]),
                  global_mert=torch.randn(1,8,1024),global_mert_lengths=torch.tensor([8]),
                  mert_bar=torch.randn(1,4,1024),mert_bar_lengths=torch.tensor([4]))
        first=model(**base)
        changed=dict(base,mert_audio=base['mert_audio'].flip(1),
                     global_mert=base['global_mert'].flip(1))
        second=model(**changed)
        self.assertGreater(float((first['token']-second['token']).detach().abs().max()),1e-7)
        with torch.no_grad():model.mert_plan_bias.weight.normal_(0,.1)
        third=model(**base)
        self.assertGreater(float((first['plan']-third['plan']).detach().abs().max()),1e-7)
        with torch.no_grad():model.phrase_plan_embedding.weight.normal_(0,.1)
        fourth=model(**base)
        self.assertGreater(float((first['plan']-fourth['plan']).detach().abs().max()),1e-7)
        first['token'].square().mean().backward()
        self.assertGreater(float(model.mert_frontend[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(model.mert_bar_project[1].weight.grad.abs().sum()),0.)

if __name__ == '__main__': unittest.main()
