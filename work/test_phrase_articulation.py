import unittest

import torch

from context_objective_version import OBJECTIVE_VERSION, ROLE_OBJECTIVE_VERSION, SUPPORTED_OBJECTIVES
from context_training_loss import phrase_articulation_loss


class PhraseArticulationTests(unittest.TestCase):
    def test_same_object_total_does_not_hide_missing_chords(self):
        truth = torch.tensor([[[2., 2.], [2., 3.], [0., 0.]]]).log1p()
        guessed = torch.tensor([[[2., 2.], [3., 3.], [0., 0.]]]).log1p().requires_grad_()
        roles = torch.tensor([[9, 10, 10]])
        valid = torch.tensor([[True, True, False]])
        loss = phrase_articulation_loss(guessed, truth, roles, valid)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertNotEqual(guessed.grad[0, 1, 0].item(), 0)
        self.assertTrue(torch.equal(guessed.grad[0, 2], torch.zeros(2)))
        self.assertEqual(phrase_articulation_loss(truth, truth, roles, valid).item(), 0)

    def test_short_chorus_has_same_weight_as_long_verse(self):
        target = torch.zeros(1, 5, 2)
        prediction = target.clone()
        prediction[0, 4, 0] = 1.
        roles = torch.tensor([[9, 9, 9, 9, 10]])
        valid = torch.ones_like(roles, dtype=torch.bool)
        self.assertAlmostEqual(phrase_articulation_loss(prediction, target, roles, valid).item(), .125)
        self.assertIn(ROLE_OBJECTIVE_VERSION, SUPPORTED_OBJECTIVES)
        self.assertNotEqual(OBJECTIVE_VERSION, ROLE_OBJECTIVE_VERSION)


if __name__ == '__main__':
    unittest.main()
