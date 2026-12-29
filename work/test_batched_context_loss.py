import unittest
import torch

from chart_schema_v3 import VOCAB_SIZE
from context_objective_version import SAMPLEWISE_OBJECTIVES, LEGACY_OBJECTIVE_VERSION
from context_training_loss import context_loss
from reference_context_v4 import E_ZONE, FIRST_KEY


class BatchedContextLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prior = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, prior)

    def compare(self, lengths, *, dual=True, weights=None, empty=False, version=None):
        gen = torch.Generator().manual_seed(56)
        b, n = len(lengths), max(lengths)
        def rnd(*shape):
            return torch.rand(*shape, generator=gen)
        predictions = dict(token=rnd(b, 19, VOCAB_SIZE), plan=rnd(b, n, 12)*2-.4,
                           rhythm=rnd(b, n, 16))
        target = (rnd(b, 19)*VOCAB_SIZE).long()
        target[:, :5] = torch.tensor([0, FIRST_KEY, E_ZONE, FIRST_KEY+2, 2])
        valid = rnd(b, n) > .07
        groove = rnd(b, n, 16)
        groove[:, ::4] = 0.
        expected = rnd(b, n, 12)
        expected[:, ::6] = 0.
        kwargs = dict(bar_lengths=lengths, quality_weights=weights)
        if version:
            kwargs['objective_version'] = version
        if dual:
            predictions.update(mert_plan=rnd(b, n, 12), mert_rhythm=rnd(b, n, 16))
            kwargs.update(section_roles=torch.arange(n).remainder(11)[None].expand(b, n),
                          forbidden_tokens=rnd(b, 19, VOCAB_SIZE) < .04,
                          bar_audio=rnd(b, n, 112), hand_flow_weights=rnd(b, 19)*2,
                          hand_reach_pairs=torch.tensor([[[1, 7, 2], [3, 4, 0]]]*b),
                          tempo_examples=torch.tensor([[[3., 4., .7], [1., 5., 1.3]]]*b),
                          counterfactual_plan=rnd(b, n, 12).requires_grad_(),
                          counterfactual_different=torch.arange(b).remainder(2).bool(),
                          counterfactual_mert_plan=rnd(b, n, 12).requires_grad_(),
                          counterfactual_mert_different=torch.ones(b, dtype=torch.bool))
        if empty:
            valid.fill_(False)
        inputs = [x.requires_grad_() for x in predictions.values()]
        inputs += [v for v in kwargs.values() if torch.is_tensor(v) and v.requires_grad]
        def run(fast):
            loss, parts = context_loss(predictions, target, expected, groove, valid, batched=fast, **kwargs)
            grads = torch.autograd.grad(loss, inputs, allow_unused=True, materialize_grads=True)
            return loss, parts, grads
        a, first, ag = run(False)
        b, second, bg = run(True)
        self.assertEqual(set(first), set(second))
        for name in first:
            self.assertAlmostEqual(first[name], second[name], delta=2e-6, msg=name)
        torch.testing.assert_close(a, b, rtol=2e-6, atol=2e-6)
        for left, right in zip(ag, bg):
            torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)

    def test_dual_stream_and_both_counterfactuals(self):
        self.compare([41, 23, 64, 101], weights=torch.tensor([.83, .9, 1.05, 1.11]))

    def test_cpu_autocast_and_unweighted_validation(self):
        with torch.autocast('cpu', dtype=torch.bfloat16):
            self.compare([101, 65, 29, 98])

    def test_old_and_current_objectives(self):
        for objective in SAMPLEWISE_OBJECTIVES:
            self.compare([2, 4, 8, 9], version=objective)
        self.compare([5, 8], version=LEGACY_OBJECTIVE_VERSION)

    def test_short_last_batch_and_empty_rows(self):
        self.compare([1], dual=False)
        self.compare([1, 3, 8], empty=True)
        self.compare([8, 12], weights=torch.tensor([0., 1.]))
        self.compare([23, 7], dual=False)


if __name__ == '__main__':
    unittest.main()
