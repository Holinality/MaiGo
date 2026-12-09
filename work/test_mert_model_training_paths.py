"""Regression tests for mixed-duration batches and the MERT bar-order objective."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO, LENGTH_AWARE_AUDIO
from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig


class MERTBatchTests(unittest.TestCase):
    def test_cache_precision_lengths_and_suffix_supervision(self):
        from context_dataset_v4 import mert_collate
        from test_mert_training_integration import TinyMERTDataset
        data = TinyMERTDataset(None, 'train')
        items = [data[0], data[1]]
        items[0].update(mert_audio=np.full((2, 1024), .125, np.float16),
                        hand_flow_positions=[0, 1], hand_flow_boundary=[0])
        items[1]['global_mert'] = np.full((5, 1024), 1.0001, np.float32)
        packed = mert_collate(items)
        self.assertEqual(packed['mert_audio'].dtype, torch.float16)
        self.assertEqual(packed['mert_lengths'].tolist(), [2, 6])
        self.assertTrue(torch.all(packed['mert_audio'][0, :2] == .125))
        self.assertEqual(packed['mert_audio'][0, 2:].count_nonzero().item(), 0)
        self.assertEqual(packed['global_mert'].dtype, torch.float32)
        torch.testing.assert_close(packed['global_mert'][1, :5], torch.from_numpy(items[1]['global_mert']),
                                   rtol=0, atol=0)
        self.assertEqual(packed['hand_flow_weights'][0].tolist(), [0., 1., 0., 0.])
        items[0]['mert_bar_audio'] = items[0]['mert_bar_audio'][:1]
        with self.assertRaisesRegex(ValueError, '小节数'):
            mert_collate(items)


class MERTTrainingPathTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74)
        torch.set_num_threads(2)
        self.model = ContextChartTransformer060(
            MERTModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1,
                            dim_ff=64, dropout=0),
            audio_padding_policy=DUAL_LENGTH_AWARE_AUDIO,
        ).eval()
        self.batch = dict(
            audio=torch.randn(2, 24, 80), audio_lengths=torch.tensor([10, 24]),
            global_audio=torch.randn(2, 8, 80), metadata=torch.randn(2, 5),
            bar_audio=torch.randn(2, 5, 112), bar_lengths=torch.tensor([3, 5]),
            chart_type=torch.ones(2, dtype=torch.long),
            prior_phrase=torch.zeros(2, 0, dtype=torch.long),
            reference_phrase=torch.zeros(2, 0, dtype=torch.long),
            section_roles=torch.zeros(2, 5, dtype=torch.long),
            mert_audio=torch.randn(2, 25, 1024), mert_lengths=torch.tensor([9, 25]),
            global_mert=torch.randn(2, 8, 1024), global_mert_lengths=torch.tensor([4, 8]),
            mert_bar=torch.randn(2, 5, 1024), mert_bar_lengths=torch.tensor([3, 5]),
        )

    def test_short_song_is_independent_of_other_song_and_padding(self):
        batch = self.batch
        solo = {k: v[:1] for k, v in batch.items()}
        for name, length in (('audio', 10), ('bar_audio', 3), ('section_roles', 3),
                             ('mert_audio', 9), ('global_mert', 4), ('mert_bar', 3)):
            solo[name] = solo[name][:, :length]
        previous = torch.tensor([[1, 5, 6, 7]])
        with torch.no_grad():
            expected = self.model(**solo, previous={'token': previous})
            # Reproduce the original local GroupNorm issue with ordinary zero padding.
            batch['mert_audio'][0, 9:] = 0
            self.model.audio_padding_policy = LENGTH_AWARE_AUDIO
            old = self.model(**batch, previous={'token': previous.expand(2, -1)})
            self.assertGreater((old['token'][0] - expected['token'][0]).abs().max().item(), 1e-4)
            self.model.audio_padding_policy = DUAL_LENGTH_AWARE_AUDIO
        for key, length in (('audio', 10), ('mert_audio', 9), ('global_mert', 4), ('mert_bar', 3)):
            batch[key][0, length:] = float('nan')
        batch['mert_audio'].requires_grad_()
        result = self.model(**batch, previous={'token': previous.expand(2, -1)})
        torch.testing.assert_close(result['token'][0], expected['token'][0], rtol=1e-5, atol=2e-6)
        for key in ('plan', 'rhythm', 'mert_plan', 'mert_rhythm'):
            torch.testing.assert_close(result[key][0, :3], expected[key][0], rtol=1e-5, atol=2e-6)
        result['token'][0].square().mean().backward()
        grad = batch['mert_audio'].grad[0]
        self.assertGreater(grad[:9].abs().sum().item(), 0)
        self.assertEqual(grad[9:].abs().sum().item(), 0)

    def test_shifted_bar_probe_matches_full_outputs_and_gradients(self):
        batch = dict(self.batch, mert_bar=self.batch['mert_bar'].roll(1, 1))
        model = self.model
        with torch.no_grad():
            model.mert_plan_bias.weight.normal_(std=.1)
        expected = model.encode_context(**batch, return_mert_probe=True)[4]
        params = tuple(model.parameters())
        expected_grads = torch.autograd.grad(expected.square().mean(), params, allow_unused=True)
        with (patch.object(model.audio_encoder, 'forward', wraps=model.audio_encoder.forward) as native,
              patch.object(model.mert_encoder, 'forward', wraps=model.mert_encoder.forward) as local):
            result = model.predict_mert_probe(batch['global_mert'], batch['global_mert_lengths'],
                                              batch['mert_bar'], batch['mert_bar_lengths'])
            native.assert_not_called()
            local.assert_not_called()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        grads = torch.autograd.grad(result.square().mean(), params, allow_unused=True)
        for left, right in zip(grads, expected_grads):
            if right is None:
                self.assertIsNone(left)
            else:
                torch.testing.assert_close(left, right, rtol=0, atol=0)
