"""Geometry priorities follow recorded attacks, including actual slice joins."""
from fractions import Fraction
import unittest

import torch
from chart_schema_v3 import ALPHABET, VOCAB_SIZE
from context_objective_version import ARTICULATION_OBJECTIVE_VERSION, OBJECTIVE_VERSION
from context_training_loss import context_loss, hand_flow_losses
from training_hand_flow import annotate_windows, window_geometry


class GeometryFlowTests(unittest.TestCase):
    def test_marks_keys_never_control_or_duration_digits(self):
        text = '(180){8}1h[8:3]/3,4V27[4:1],A6,,,D4/7,E'
        positions, boundary, last = window_geometry(text, '0', Fraction(-1, 3))
        self.assertEqual(''.join(text[i] for i in positions), '13427647')
        self.assertEqual(''.join(text[i] for i in boundary), '134276')
        self.assertEqual(last, Fraction(5, 6))

    def test_contiguous_windows_get_prior_contact_but_gaps_and_charts_do_not(self):
        records = [
            dict(chart='one', difficulty=5, start='0', end='1/3', text='(180){8}1/2,E'),
            dict(chart='one', difficulty=5, start='1/3', end='2/3', text='(180){8}3,E'),
            dict(chart='one', difficulty=5, start='1', end='4/3', text='(180){8}4,E'),
            dict(chart='two', difficulty=5, start='1/3', end='2/3', text='(180){8}5,E'),
        ]
        annotate_windows(records[::-1])
        self.assertEqual(records[1]['hand_flow_boundary'], [8])
        self.assertTrue(all(not records[i]['hand_flow_boundary'] for i in (0, 2, 3)))

    def test_timed_joins_are_supervised_and_padding_silence_stays_out(self):
        plan = torch.zeros(1, 4, 12)
        plan[0, :, 0] = torch.tensor([1., 1., 0., 1.])
        plan[0, 1, 8] = .8  # A real change remains positive supervision.
        predicted = torch.zeros_like(plan, requires_grad=True)
        logits = torch.zeros(1, 4, VOCAB_SIZE, requires_grad=True)
        target = torch.tensor([[4, 5, 10, 0]])
        weight = torch.tensor([[0., 2., 1., 0.]])
        flow, geometry = hand_flow_losses(predicted, plan, torch.tensor([[True, True, True, False]]),
                                           logits, target, weight)
        self.assertGreater(flow.item(), 0.)
        (flow + geometry).backward()
        self.assertLess(predicted.grad[0, 1, 8].item(), 0.)
        self.assertTrue(torch.equal(predicted.grad[0, 2:], torch.zeros(2, 12)))
        self.assertEqual(logits.grad[0, 0].abs().sum().item(), 0.)
        self.assertAlmostEqual(logits.grad[0, 1, 5].item() / logits.grad[0, 2, 10].item(), 2.)

    def test_current_loss_penalizes_proven_forbidden_keys_while_050_ignores_new_targets(self):
        token = ALPHABET.index('2') + 3
        predicted = dict(plan=torch.zeros(1, 2, 12), rhythm=torch.zeros(1, 2, 16),
                         token=torch.zeros(1, 1, VOCAB_SIZE))
        forbid = torch.zeros_like(predicted['token'], dtype=torch.bool)
        forbid[0, 0, token] = True
        inputs = dict(predictions=predicted, target=torch.tensor([[ALPHABET.index('1') + 3]]),
                      plan_target=torch.zeros_like(predicted['plan']),
                      rhythm_target=torch.zeros_like(predicted['rhythm']),
                      plan_valid=torch.ones(1, 2, dtype=torch.bool), forbidden_tokens=forbid)
        baseline, older = context_loss(**inputs, objective_version=ARTICULATION_OBJECTIVE_VERSION)
        baseline_with_flow, _ = context_loss(**inputs, objective_version=ARTICULATION_OBJECTIVE_VERSION,
                                             hand_flow_weights=torch.ones(1, 1))
        current, revised = context_loss(**inputs, objective_version=OBJECTIVE_VERSION)
        self.assertEqual(baseline.item(), baseline_with_flow.item())
        self.assertIn('phrase_articulation', older)
        self.assertNotIn('hand_geometry', older)
        self.assertIn('hand_geometry', revised)
        self.assertGreater(current.item(), baseline.item())


if __name__ == '__main__':
    unittest.main()
