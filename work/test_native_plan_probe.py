"""CPU-only parity for the optional native-bar counterfactual plan path."""
import unittest
from unittest.mock import patch

import torch

from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO
from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig
from learning_profile_v4 import BASE_PROFILE, ENHANCED_PROFILE
from sustain_context_v4 import STATE_WIDTH


class NativePlanProbeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(331)
        torch.set_num_threads(2)
        self.batch = dict(
            audio=torch.randn(2, 24, 80), audio_lengths=torch.tensor([13, 24]),
            global_audio=torch.randn(2, 8, 80), metadata=torch.randn(2, 5),
            bar_audio=torch.randn(2, 5, 112), bar_lengths=torch.tensor([3, 5]),
            chart_type=torch.tensor([0, 1]),
            prior_phrase=torch.tensor([[3, 4, 0], [5, 6, 7]]),
            reference_phrase=torch.tensor([[4, 0], [5, 6]]),
            section_roles=torch.tensor([[2, 2, 10, 0, 0], [2, 2, 10, 10, 10]]),
            mert_audio=torch.randn(2, 25, 1024), mert_lengths=torch.tensor([11, 25]),
            global_mert=torch.randn(2, 8, 1024), global_mert_lengths=torch.tensor([4, 8]),
            mert_bar=torch.randn(2, 5, 1024), mert_bar_lengths=torch.tensor([3, 5]),
        )
        # The tested input is the counterfactual native bar stream, rather
        # than a zero plan or a plan re-used from the actual forward pass.
        self.batch['bar_audio'] = self.batch['bar_audio'].roll(1, dims=1)

    def model(self, profile=BASE_PROFILE, dropout=.2):
        result = ContextChartTransformer060(
            MERTModelConfig(d_model=32, nhead=4, encoder_layers=1, decoder_layers=1,
                            dim_ff=64, dropout=dropout), learning_profile=profile,
            audio_padding_policy=DUAL_LENGTH_AWARE_AUDIO)
        with torch.no_grad():
            result.mert_local_plan_gate.fill_(.3)
            result.mert_plan_bias.weight.normal_(std=.02)
        return result

    def assert_plan_and_gradient_parity(self, model, batch):
        params = tuple(model.parameters())
        expected = model.encode_context(**batch)[2]
        before = torch.autograd.grad(expected.square().mean(), params, allow_unused=True)
        actual = model.predict_native_probe(**batch)
        after = torch.autograd.grad(actual.square().mean(), params, allow_unused=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for first, second in zip(before, after):
            if first is None:
                self.assertIsNone(second)
            else:
                torch.testing.assert_close(second, first, rtol=0, atol=0)

    def test_eval_outputs_and_all_parameter_gradients_match(self):
        self.assert_plan_and_gradient_parity(self.model().eval(), self.batch)

    def test_dropout_zero_training_with_sustain_inputs_matches(self):
        model = self.model(ENHANCED_PROFILE, dropout=0).train()
        batch = dict(self.batch, sustain_state=torch.zeros(2, 1, STATE_WIDTH),
                     sustain_lengths=torch.tensor([0, 1]))
        self.assert_plan_and_gradient_parity(model, batch)

    def test_local_event_encoders_are_not_called_but_plan_streams_remain(self):
        model = self.model().eval()
        watched = ('audio_encoder', 'global_encoder', 'bar_encoder', 'section_encoder',
                   'phrase_encoder', 'mert_frontend', 'mert_encoder',
                   'mert_global_encoder', 'mert_bar_encoder')
        from contextlib import ExitStack
        counts = {}
        for path in ('encode_context', 'predict_native_probe'):
            with ExitStack() as stack:
                spies = {name: stack.enter_context(patch.object(
                    getattr(model, name), 'forward', wraps=getattr(model, name).forward))
                    for name in watched}
                getattr(model, path)(**self.batch)
                counts[path] = {name: spy.call_count for name, spy in spies.items()}
        old, new = counts['encode_context'], counts['predict_native_probe']
        self.assertGreater(old['mert_frontend'], 0)
        self.assertEqual(old['mert_encoder'], 1)
        self.assertEqual(new['mert_frontend'], 0)
        self.assertEqual(new['mert_encoder'], 0)
        for name in set(watched) - {'mert_frontend', 'mert_encoder'}:
            self.assertEqual(new[name], old[name], name)
            self.assertGreater(new[name], 0, name)

    def test_global_fallback_matches_full_plan(self):
        batch = {key: value for key, value in self.batch.items()
                 if key not in ('global_mert', 'global_mert_lengths')}
        model = self.model().eval()
        torch.testing.assert_close(model.predict_native_probe(**batch),
                                   model.encode_context(**batch)[2], rtol=0, atol=0)

    def test_explicit_global_plan_does_not_need_local_event_features(self):
        model = self.model().eval()
        batch = {key: value for key, value in self.batch.items()
                 if key not in ('mert_audio', 'mert_lengths')}
        torch.testing.assert_close(model.predict_native_probe(**batch),
                                   model.encode_context(**self.batch)[2], rtol=0, atol=0)

    def test_native_bar_displacement_still_changes_the_plan(self):
        model = self.model().eval()
        first = model.predict_native_probe(**self.batch)
        changed = dict(self.batch, bar_audio=self.batch['bar_audio'].roll(1, dims=1))
        second = model.predict_native_probe(**changed)
        self.assertGreater((first-second).abs().max().item(), 1e-5)


if __name__ == '__main__':
    unittest.main()
