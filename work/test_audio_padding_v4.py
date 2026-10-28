import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from audio_padding_v4 import LEGACY_AUDIO,LENGTH_AWARE_AUDIO,local_features,validate_audio_policy
from context_transformer_v4 import ContextChartTransformer,ContextChartTransformer043
from model_v2 import ModelConfig


def small():return ModelConfig(d_model=32,nhead=4,encoder_layers=1,decoder_layers=1,dim_ff=64,dropout=0)


class AudioLengthTests(unittest.TestCase):
    def test_reproduce_legacy_batch_padding_contamination_and_fix(self):
        torch.manual_seed(23)
        model=ContextChartTransformer043(small()).eval()
        short=torch.randn(1,17,80);long=torch.randn(1,65,80)
        padded=torch.cat((torch.nn.functional.pad(short,(0,0,0,48)),long))
        global_audio=torch.randn(1,8,80);meta=torch.randn(1,5)
        with torch.inference_mode():
            solo,_=model.encode_audio(short,torch.tensor([17]),global_audio,meta)
            batched,mask=model.encode_audio(padded,torch.tensor([17,65]),global_audio.expand(2,-1,-1),meta.expand(2,-1))
            prefix=9;count=5
            gap=float((solo[0,prefix:]-batched[0,prefix:prefix+count]).abs().max())
            self.assertGreater(gap,.01)
            model.audio_padding_policy=LENGTH_AWARE_AUDIO
            solo,_=model.encode_audio(short,torch.tensor([17]),global_audio,meta)
            batched,mask=model.encode_audio(padded,torch.tensor([17,65]),global_audio.expand(2,-1,-1),meta.expand(2,-1))
            torch.testing.assert_close(solo[0],batched[0,:prefix+count],rtol=1e-5,atol=2e-6)
            self.assertEqual(int((~mask[0]).sum()),prefix+count)
            # Padded samples, including invalid NaNs, never enter the frontend.
            padded[0,17:]=float('nan')
            dirty,_=model.encode_audio(padded,torch.tensor([17,65]),global_audio.expand(2,-1,-1),meta.expand(2,-1))
            torch.testing.assert_close(solo[0],dirty[0,:prefix+count],rtol=1e-5,atol=2e-6)

    def test_grouping_keeps_order_gradients_and_exact_lengths(self):
        torch.manual_seed(24);model=ContextChartTransformer(small())
        audio=torch.randn(4,33,80,requires_grad=True);lengths=torch.tensor([17,33,17,1])
        values,padding=local_features(model.audio_frontend,audio,lengths)
        for index,length in enumerate(lengths.tolist()):
            expected=model.audio_frontend(audio[index:index+1,:length].transpose(1,2)).transpose(1,2)[0]
            torch.testing.assert_close(values[index,:len(expected)],expected,rtol=1e-5,atol=2e-6)
            self.assertEqual(int((~padding[index]).sum()),(length+3)//4)
        values.square().sum().backward()
        self.assertGreater(float(model.audio_frontend[0].weight.grad.abs().sum()),0)
        self.assertGreater(float(audio.grad[0,:17].abs().sum()),0)
        self.assertEqual(float(audio.grad[0,17:].abs().sum()),0)

    def test_invalid_lengths_fail_before_encoding(self):
        model=ContextChartTransformer(small());audio=torch.randn(2,17,80)
        for lengths in (torch.tensor([0,17]),torch.tensor([18,17]),torch.tensor([1.5,2.]),torch.tensor([17])):
            with self.assertRaises(ValueError):local_features(model.audio_frontend,audio,lengths)
        with self.assertRaises(ValueError):validate_audio_policy('unknown')

    def test_checkpoint_policy_is_saved_loaded_and_missing_defaults_to_legacy(self):
        from checkpoint_store import save,read
        from generate_context_v4 import load_model
        from chart_schema_v3 import ALPHABET
        from dataclasses import asdict
        torch.manual_seed(25);model=ContextChartTransformer043(small())
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for policy in (None,LEGACY_AUDIO,LENGTH_AWARE_AUDIO):
                value=dict(schema=model.architecture,model_config=asdict(small()),model=model.state_dict(),
                           alphabet=ALPHABET,updates=1,next_epoch=2,next_batch=0)
                if policy is not None:value['audio_padding_policy']=policy
                path=save(value,folder)
                self.assertEqual(read(path.with_suffix('.json'))['audio_padding_policy'],policy)
                with patch('generate_context_v4.references',return_value=[]):
                    loaded,provenance=load_model(path,'dx',5,12,torch.device('cpu'))
                self.assertEqual(loaded.audio_padding_policy,policy or LEGACY_AUDIO)
                self.assertEqual(provenance['audio_padding_policy'],policy or LEGACY_AUDIO)


@unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
class ResumePolicyTests(unittest.TestCase):
    def test_resume_inherits_saved_policy_not_new_default_or_gui_override(self):
        from v3_worker import train,Reporter
        from checkpoint_store import latest
        from test_context_training_integration import TinyDataset
        config=dict(architecture=ContextChartTransformer.architecture,batch_size=1,
                    gradient_accumulation=1,epochs=1,learning_rate=.0002,weight_decay=.01,
                    num_workers=0,clip_grad_norm=1.,hours=0,compile=False)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audit=root/'audit.json';audit.write_text('{}',encoding='utf-8')
            config['catalog_audit']=str(audit)
            with patch('context_dataset_v4.ContextDataset',TinyDataset),patch('train_syntax_v3.ModelConfig',side_effect=lambda:small()):
                for policy in (LEGACY_AUDIO,LENGTH_AWARE_AUDIO):
                    first=root/(policy+'-first');first.mkdir()
                    train(dict(config,audio_padding_policy=policy),root/'cache',first,Reporter(first))
                    initial=latest(first)
                    second=root/(policy+'-resumed');second.mkdir()
                    # GUI override is intentionally ignored for exact resume.
                    train(dict(config,epochs=2,resume=str(initial),audio_padding_policy=(LENGTH_AWARE_AUDIO if policy==LEGACY_AUDIO else LEGACY_AUDIO)),
                          root/'cache',second,Reporter(second))
                    saved=torch.load(latest(second),map_location='cpu',weights_only=False)
                    self.assertEqual(saved['audio_padding_policy'],policy)
                    self.assertEqual(saved['next_epoch'],3)


if __name__=='__main__':unittest.main()
