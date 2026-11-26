from chart_schema_v3 import ALPHABET
from training_schedule import (causal_target_prefix, context_input_dropout,
                               learning_rate_factor, validation_decision)
import unittest


class TrainingScheduleTests(unittest.TestCase):
    def test_warmup_then_cosine_decay(self):
        total = 100
        factors = [learning_rate_factor(step, total, warmup_fraction=.05, min_ratio=.1)
                   for step in (0, 4, 6, 50, 99)]
        self.assertAlmostEqual(factors[0], .2)
        self.assertAlmostEqual(factors[1], 1.)
        self.assertLess(factors[2], factors[1])
        self.assertLess(factors[3], factors[2])
        self.assertLess(factors[4], factors[3])
        self.assertGreaterEqual(factors[-1], .1)

    def test_invalid_schedule_is_rejected(self):
        for warmup, minimum in ((-.1, .1), (1, .1), (.1, 0), (.1, 1.1)):
            with self.subTest(warmup=warmup, minimum=minimum):
                with self.assertRaises(ValueError):
                    learning_rate_factor(0, 10, warmup_fraction=warmup, min_ratio=minimum)

    def test_context_dropout_is_worker_independent(self):
        first = context_input_dropout('song-a:0', 3)
        self.assertEqual(first, context_input_dropout('song-a:0', 3))
        values = {context_input_dropout(f'song-{index}:0', 3) for index in range(20)}
        self.assertEqual(len(values), 4)

    def test_validation_decision_resets_on_improvement_and_stops_on_patience(self):
        self.assertEqual(validation_decision(.8,None,0,2),(True,.8,0,False))
        self.assertEqual(validation_decision(.81,.8,0,2),(False,.8,1,False))
        self.assertEqual(validation_decision(.82,.8,1,2),(False,.8,2,True))
        self.assertEqual(validation_decision(.7,.8,1,2),(True,.7,0,False))

    def test_causal_prefix_is_comma_aligned_and_full_probability_keeps_suffix(self):
        comma = ALPHABET.index(',') + 3
        tokens = []
        for _ in range(80):
            tokens.extend([3, 4, 5, comma])
        tokens.append(2)
        prefix = causal_target_prefix(tokens, identity='song:5:12', epoch=2, probability=1)
        self.assertGreaterEqual(prefix, 24)
        self.assertEqual(tokens[prefix - 1], comma)
        self.assertGreaterEqual(len(tokens) - prefix, 32)
        self.assertEqual(causal_target_prefix(tokens, identity='song:5:12', epoch=2, probability=0), 0)


if __name__ == '__main__':
    unittest.main()
