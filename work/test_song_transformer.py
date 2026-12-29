"""Regression tests for the actual neural path, independent of chart export."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from song_checkpoint import load_song_head
from song_features import meter_audio
from song_transformer import SongTransformer, SCHEMA, OBJECTIVE, section_layout, song_loss
from train_song_planner import split_rows


class WholeSongModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(247)
        self.net = SongTransformer(16,32,dropout=0.).eval()
        self.x = torch.randn(1,15,196)
        self.roles = torch.tensor([[9]*7+[10]*3+[9]*5])
        self.valid = torch.ones_like(self.roles,dtype=torch.bool)

    def test_padded_tail_cannot_change_a_song(self):
        p,r = self.net.predict(self.x,self.roles,self.valid)
        x = torch.nn.functional.pad(self.x,(0,0,0,6),value=float('nan'))
        roles = torch.nn.functional.pad(self.roles,(0,6),value=55)
        mask = torch.nn.functional.pad(self.valid,(0,6))
        q,s = self.net.predict(x,roles,mask)
        torch.testing.assert_close(p,q[:,:15],atol=2.e-6,rtol=1.e-5)
        torch.testing.assert_close(r,s[:,:15],atol=2.e-6,rtol=1.e-5)
        self.assertTrue((q[:,15:]==0).all() and (s[:,15:]==0).all())

    def test_acoustic_section_reentry_and_rest(self):
        self.valid[0,4] = False
        w = section_layout(self.roles,self.valid)[0]
        self.assertAlmostEqual(float(w[1,3]),.25)
        self.assertEqual(float(w[1,6]),0.)
        self.assertEqual(float(w[6,10]),0.)
        self.assertEqual(float(w[4].sum()),0.)
        self.assertAlmostEqual(float(w[7,9]),1/3,places=6)

    def test_remote_bar_influences_first_bar_and_both_streams_receive_gradients(self):
        x = self.x.requires_grad_(True)
        p,r,_ = self.net(x,self.roles,self.valid)
        (p[0,0].square().sum()+r[0,0].square().sum()).backward()
        # Far outside the local convolutions and across two section changes.
        for block in (slice(0,16),slice(16,32)):
            self.assertGreater(x.grad[0,-1,block].abs().sum().item(),0.)

    def test_one_bar_loss_no_events_and_training_update(self):
        valid,roles = self.valid[:,:1],self.roles[:,:1]
        output = self.net(self.x[:,:1],roles,valid)
        y = torch.ones(1,1,12)
        loss,terms = song_loss(self.net,output,y,torch.zeros(1,1,16),roles,valid)
        self.assertTrue(torch.isfinite(terms).all())
        self.assertEqual(terms[-3:].abs().sum().item(),0.)
        original = self.net.plan.weight.clone()
        optimizer = torch.optim.AdamW(self.net.parameters(),lr=1.e-3)
        loss.backward()
        optimizer.step()
        self.assertFalse(torch.equal(original,self.net.plan.weight))

    def test_invalid_labels_have_no_loss_or_gradient(self):
        valid = self.valid.clone()
        valid[0,5] = False
        outputs = self.net(self.x,self.roles,valid)
        y = torch.rand(1,15,12)
        rhythm = torch.rand(1,15,16).softmax(-1)
        def loss():
            return song_loss(self.net,outputs,y,rhythm,self.roles,valid)[0]
        before = loss()
        y[~valid] = float('nan')
        rhythm[~valid] = float('nan')
        torch.testing.assert_close(loss(),before)
        loss().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.net.parameters()))

    def test_meter_respects_tempo_changes_and_empty_padding(self):
        a = np.zeros((345,80),np.float32)
        a[:,76] = np.linspace(0.,1.,len(a))
        cells = [dict(beat='0',end_beat='2',start='0',end='1',bpm=120),
                 dict(beat='2',end_beat='4',start='1',end='3',bpm=60)]
        fixed = meter_audio(a,[(0.,3.)],cells)
        linear = meter_audio(a,[(0.,3.)])
        self.assertLess(fixed[0,24],linear[0,24])
        self.assertFalse(meter_audio(a,[(5.,6.)]).any())

    def test_cross_split_feature_rejected(self):
        a=dict(audio_sha256='a',split='train',plan_file='a',valid=self.valid)
        other=dict(a,plan_file='b',split='test')
        with self.assertRaisesRegex(ValueError,'leakage'):
            split_rows(dict(schema='maigo-song-features-v1',rows=[a,other]))

    def test_legacy_checkpoint_and_invalid_song_identity(self):
        self.assertIsNone(load_song_head({},'dx',5))
        with self.assertRaises(ValueError):
            load_song_head(dict(song_planner_schema=SCHEMA),'dx',5)
        ck=dict(generation_only=True,model_config={'d_model':16},song_base_sha256='base',
                song_planner_schema=SCHEMA,song_planner=dict(base_width=16,width=128,
                schema=SCHEMA,objective=OBJECTIVE,base_sha256='base',epoch=2,updates=5,
                validation={'total':.8},model=SongTransformer(16).state_dict()))
        self.assertFalse(load_song_head(ck,'dx',5).training)
        for kind,slot in [('standard',5),('dx',1),('dx',7)]:
            with self.assertRaises(ValueError):
                load_song_head(ck,kind,slot)
        with self.assertRaises(ValueError):
            load_song_head(dict(ck,song_base_sha256='wrong'),'dx',5)
        ck['song_planner']['model']['scale'][0]=float('nan')
        with self.assertRaises(ValueError):
            load_song_head(ck,'dx',5)

    def test_main_inference_skips_all_local_heads(self):
        from generate_mct_v4 import TransformerProfile
        from generate_context_v4 import InferenceTransformer060
        from context_transformer_v4 import MERTModelConfig
        model = InferenceTransformer060(MERTModelConfig(d_model=32,nhead=4,dim_ff=64,
                                            encoder_layers=1,decoder_layers=1,dropout=0.))
        model.configure('dx',[])
        model.song_planner=SongTransformer(32,32)
        model.eval()
        model.set_mert_features(np.zeros((300,1024)),np.zeros((32,1024)))
        with patch('generate_context_v4.load_model',return_value=(model,{'updates':1})):
            profile=TransformerProfile('test','dx',5,13.7,torch.device('cpu'))
        with patch('local_audio_plan_v4.local_plan_windows',side_effect=AssertionError), \
             patch.object(model,'predict_whole_song',wraps=model.predict_whole_song) as forward, \
             patch.object(profile,'load_semantics'):
            profile.prepare(np.zeros((2500,80),np.float32),180.,0.,[])
            forward.assert_called_once()
        self.assertEqual(profile.provenance['local_plan_windows'],[])
        self.assertTrue(len(profile.plan)>10 and np.isfinite(profile.plan).all())


if __name__=='__main__':
    unittest.main()
