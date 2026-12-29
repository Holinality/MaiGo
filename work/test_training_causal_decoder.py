import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from context_dataset_v4 import collate
from model_v2 import ModelConfig
from train_syntax_v3 import SyntaxTransformer


class TrainingCausalDecoderTests(unittest.TestCase):
    def setUp(self):
        rng_state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, rng_state)
        torch.manual_seed(14)
        config = ModelConfig(d_model=16, nhead=4, encoder_layers=1, decoder_layers=2,
                             dim_ff=32, dropout=0.)
        self.model = SyntaxTransformer(config).train()
        def item(tokens, prefix):
            return dict(tokens=tokens, target_prefix=prefix, audio=np.zeros((4, 80), np.float32),
                        global_audio=np.zeros((1, 80), np.float32), metadata=[0.]*5,
                        chart_type=1, prior_phrase=[], reference_phrase=[], section_roles=[1])
        batch = collate([item([3, 4, 5, 6, 7, 8, 2], 2), item([9, 10, 11, 2], 1)])
        self.previous = batch['previous']
        self.labels = batch['target']
        self.pad = batch['previous_padding']
        self.memory = torch.randn(2, 5, 16, requires_grad=True)
        self.blocked = torch.tensor([[False, True, False, True, True],
                                     [False, False, True, True, False]])

    def decode(self, padding, previous=None, memory=None):
        return self.model.decode_events(self.memory if memory is None else memory, self.blocked,
                                        previous or self.previous, padding)['token']

    def fast_padding(self):
        result = self.model.training_causal_padding(self.previous, self.pad, self.labels)
        self.assertIsNone(result)
        return result

    def test_real_collate_suffix_logits_and_gradients(self):
        self.assertTrue(self.labels[0, :2].eq(0).all())
        self.assertFalse(self.pad[0, :2].any())
        params = [self.memory, *self.model.decoder.parameters(),
                  *self.model.compound_embedding.parameters(), *self.model.heads.parameters()]
        def run(mask):
            scores = self.decode(mask)
            loss = F.cross_entropy(scores.transpose(1, 2), self.labels, ignore_index=0)
            return scores[~self.pad], torch.autograd.grad(loss, params)
        logits, grads = run(self.pad)
        fast_logits, fast_grads = run(self.fast_padding())
        torch.testing.assert_close(fast_logits, logits, atol=2e-6, rtol=1e-5)
        for a, b in zip(grads, fast_grads):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-5)

    def test_future_tokens_hidden_and_padding_kept_in_audio(self):
        padding = self.fast_padding()
        base = self.decode(padding)
        tokens = self.previous['token'].clone()
        tokens[0, 4:] = 17
        future = self.decode(padding, dict(token=tokens))
        torch.testing.assert_close(future[0, :4], base[0, :4])
        prefix = self.previous['token'].clone()
        prefix[0, 1] = 17
        self.assertFalse(torch.allclose(self.decode(padding, dict(token=prefix))[0, 2], base[0, 2]))
        masked = self.memory.masked_fill(self.blocked[..., None], 70.)
        torch.testing.assert_close(self.decode(padding, memory=masked), base)

    def test_reject_internal_padding_supervised_tail_and_loss_only_mask(self):
        check = self.model.training_causal_padding
        tokens = self.previous['token'].clone()
        tokens[0, 1] = 0
        hole = tokens.eq(0)
        self.assertIs(check(dict(token=tokens), hole, self.labels), hole)
        labels = self.labels.clone()
        labels[1, -1] = 5
        self.assertIs(check(self.previous, self.pad, labels), self.pad)
        loss_only = self.labels.eq(0)
        self.assertIs(check(self.previous, loss_only, self.labels), loss_only)

    def test_hint_is_opt_in_and_training_only(self):
        keys = set(self.model.state_dict())
        with patch.object(self.model.decoder, 'forward', wraps=self.model.decoder.forward) as decoder:
            self.decode(self.pad)
            self.assertNotIn('tgt_is_causal', decoder.call_args.kwargs)
            self.decode(self.fast_padding())
            self.assertTrue(decoder.call_args.kwargs['tgt_is_causal'])
            self.assertIs(decoder.call_args.kwargs['memory_key_padding_mask'], self.blocked)
            self.decode(self.pad)
            self.assertNotIn('tgt_is_causal', decoder.call_args.kwargs)
            self.model.eval()
            self.assertIs(self.model.training_causal_padding(self.previous, self.pad, self.labels),
                          self.pad)
            self.decode(None)
            self.assertNotIn('tgt_is_causal', decoder.call_args.kwargs)
        self.assertEqual(set(self.model.state_dict()), keys)


if __name__ == '__main__':
    unittest.main()
