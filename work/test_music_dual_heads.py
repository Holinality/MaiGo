"""CPU parity and guidance checks using a tiny, randomly initialized model."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig
from generate_context_v4 import InferenceTransformer060
from learning_profile_v4 import ENHANCED_PROFILE
from musical_structure import MULTISCALE_AUDIO_WIDTH
from plan_context_policy import AUDIO_PLAN_CONTEXT


class MusicDualHeadTests(unittest.TestCase):
    bars = 10  # Cross the learned eight-bar phase boundary.

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.random.default_generator.manual_seed(17)
        self.config = MERTModelConfig(d_model=16, nhead=2, encoder_layers=1,
                                      decoder_layers=1, dim_ff=32, dropout=0.)
        model = InferenceTransformer060(self.config, learning_profile=ENHANCED_PROFILE,
                                        plan_context_policy=AUDIO_PLAN_CONTEXT).eval()
        model.configure('dx', [])
        model.set_section_roles([3, 4, 10, 5, 6] * 2)
        model.set_mert_features(torch.randn(160, 1024).numpy(), torch.randn(9, 1024).numpy())
        model.set_mert_bar_features([(i/5, (i+1)/5) for i in range(self.bars)])
        # The production initialization zeros several fusion terms. Exercise
        # every contribution so omitting any of them fails the parity check.
        with torch.no_grad():
            model.mert_local_plan_gate.fill_(.41)
            for layer in (model.phrase_plan_embedding, model.phrase_rhythm_embedding,
                          model.mert_plan_bias, model.mert_rhythm_bias):
                layer.weight.normal_(std=.08)
        self.model = model
        self.inputs = dict(audio=torch.randn(1, 16, 80), audio_lengths=torch.tensor([16]),
                           metadata=torch.randn(1, 5), global_audio=torch.randn(1, 8, 80),
                           bar_audio=torch.randn(1, self.bars, MULTISCALE_AUDIO_WIDTH),
                           bar_lengths=torch.tensor([self.bars]))

    def full_heads(self, inputs):
        model = self.model
        return model.encode_context(
            **inputs, **model.mert_bar_inputs(self.bars),
            global_mert=torch.as_tensor(model.mert_global[None]),
            global_mert_lengths=torch.tensor([len(model.mert_global)]),
            mert_audio=torch.as_tensor(model.mert_local[None]),
            mert_lengths=torch.tensor([len(model.mert_local)]))[2:4]

    @torch.inference_mode()
    def test_both_heads_equal_full_encoder_with_one_song_pass_across_windows(self):
        model = self.model
        windows = [self.inputs, dict(self.inputs, audio=torch.randn(1, 24, 80),
                                     audio_lengths=torch.tensor([24]), metadata=torch.randn(1, 5))]
        expected = []
        for i, inputs in enumerate(windows):
            model.set_phrase_context({'start':str(i)}, ['1,3,'] if i else [])
            expected.append(self.full_heads(inputs))
        with (patch.object(model, '_encode_song_mert', wraps=model._encode_song_mert) as song,
              patch.object(model.mert_encoder, 'forward', wraps=model.mert_encoder.forward) as local,
              patch.object(model.mert_rhythm_probe, 'forward', wraps=model.mert_rhythm_probe.forward) as probe,
              patch.object(model.context_attention, 'forward', wraps=model.context_attention.forward) as native):
            terms = model.prepare_song_heads(self.bars)
            for i, inputs in enumerate(windows):
                model.set_phrase_context({'start':str(i)}, ['1,3,'] if i else [])
                heads = model.predict_heads(terms, **inputs)
                self.assertEqual([tuple(t.shape) for t in heads], [(1, self.bars, 12), (1, self.bars, 16)])
                torch.testing.assert_close(heads, expected[i], rtol=0, atol=0)
            self.assertEqual((song.call_count, probe.call_count, local.call_count), (1, 1, 0))
            self.assertEqual(native.call_count, len(windows))

    @torch.inference_mode()
    def test_bias_is_additive_per_window_and_per_head_before_softmax(self):
        model = self.model
        terms = model.prepare_song_heads(self.bars)
        plan, rhythm = self.full_heads(self.inputs)
        bar = torch.zeros(1, self.bars, 12, dtype=torch.float64)
        bar[0, 1, 4] = -.08
        groove = np.zeros((1, self.bars, 16), dtype=np.float32)
        groove[0, 8, 3] = .35
        for p, r in [(bar, None), (None, groove), (bar, groove), (None, None)]:
            heads = model.predict_heads(terms, bar_guidance=p, rhythm_guidance=r, **self.inputs)
            expected = (plan if p is None else plan + bar.float(),
                        rhythm if r is None else rhythm + torch.as_tensor(groove))
            torch.testing.assert_close(heads, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.predict_heads(terms, **self.inputs), (plan, rhythm), rtol=0, atol=0)

    @torch.inference_mode()
    def test_shape_precision_and_inconsistent_terms_are_rejected(self):
        model = self.model
        terms = model.prepare_song_heads(self.bars)
        for key, width in [('bar_guidance', 12), ('rhythm_guidance', 16)]:
            shape = (1, self.bars, width)
            for value in [torch.zeros(self.bars, width), torch.zeros(1, 1, width),
                          torch.zeros(2, self.bars, width), torch.zeros(1, self.bars, width+1),
                          torch.zeros(shape, dtype=torch.long), torch.full(shape, float('nan')),
                          torch.full(shape, float('inf')), torch.full(shape, 1e300, dtype=torch.float64)]:
                with self.subTest(key=key, shape=value.shape, dtype=value.dtype):
                    with self.assertRaisesRegex(ValueError, key):
                        model.predict_heads(terms, **self.inputs, **{key:value})
        with self.assertRaises(ValueError):
            model.prepare_song_heads(self.bars-1)
        for wrong in [terms[0], terms[::-1], (terms[0], terms[0])]:
            with self.assertRaises(ValueError):
                model.predict_heads(wrong, **self.inputs)

    @torch.inference_mode()
    def test_legacy_plan_and_checkpoint_contract_remain_unchanged(self):
        model = self.model
        train_model = ContextChartTransformer060(self.config, learning_profile=ENHANCED_PROFILE,
                                                  plan_context_policy=AUDIO_PLAN_CONTEXT)
        train_model.load_state_dict(model.state_dict(), strict=True)
        old_terms = model.prepare_song_plan(self.bars)
        paired = model.prepare_song_heads(self.bars)
        torch.testing.assert_close(old_terms, paired[0], rtol=0, atol=0)
        old_plan = model.predict_plan(old_terms, **self.inputs)
        torch.testing.assert_close(model.predict_heads(paired, **self.inputs)[0], old_plan, rtol=0, atol=0)
        model.load_state_dict(train_model.state_dict(), strict=True)


if __name__ == '__main__':
    unittest.main()
