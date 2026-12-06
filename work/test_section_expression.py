import unittest

import numpy as np

from section_expression import build_section_expression
from structure_analyzer_v041 import ROLE_INDEX, align


class SectionExpressionTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((1000, 80), dtype=np.float32)
        self.audio[:800, :64] = -12.0
        self.audio[:800, 76:78] = (0.14, 0.6)
        self.labels = [
            {'label': 'verse', 'start_seconds': 0, 'end_seconds': 4},
            {'label': 'chorus', 'start_seconds': 4, 'end_seconds': 8},
            {'label': 'unknown', 'start_seconds': 8, 'end_seconds': 10},
        ]
        self.target = np.full(16, 0.4, dtype=np.float32)

    def build(self, fit=False):
        return build_section_expression(
            self.audio, self.labels, fit=fit, sample_rate=100, hop_length=1,
        )

    def test_equal_density_sections_can_have_different_arrangements(self):
        self.audio[:400, :21] = -5.0
        self.audio[400:800, 43:64] = -5.0
        expression = self.build()
        verse = expression.apply(self.target, 1, 3)
        chorus = expression.apply(self.target, 5, 7)
        np.testing.assert_array_equal(verse[:2], chorus[:2])
        self.assertGreater(chorus[2], verse[2])
        self.assertLess(chorus[3], verse[3])
        self.assertGreater(chorus[8], verse[8])
        np.testing.assert_array_equal(chorus[4:8], self.target[4:8])
        np.testing.assert_allclose(expression.apply(self.target, 3, 5), self.target)

    def test_fit_can_change_configuration_but_keeps_attack_and_object_targets(self):
        self.audio[400:800, 76:78] = (0.44, 0.95)
        audio_expression = self.build()
        fit_expression = self.build(fit=True)
        self.assertGreater(audio_expression.apply(self.target, 5, 7)[0], self.target[0])
        fit_target = fit_expression.apply(self.target, 5, 7)
        np.testing.assert_array_equal(fit_target[:2], self.target[:2])
        self.assertGreater(fit_target[2], self.target[2])
        self.assertEqual(fit_target[5], self.target[5])
        self.assertIs(fit_expression.apply(self.target, 8, 10), self.target)

    def test_sustained_chorus_uses_longer_elements_without_more_attacks(self):
        self.audio[400:800, 76:78] = (0.10, 0.90)
        expression = self.build()
        chorus = expression.apply(self.target, 5, 7)
        self.assertLessEqual(chorus[0], self.target[0])
        self.assertGreater(chorus[2], self.target[2])
        self.assertGreater(chorus[3], self.target[3])

    def test_quiet_chorus_is_not_raised_and_silence_is_neutral(self):
        self.audio[:400, 76:78] = (0.48, 1.1)
        self.assertLess(self.build().apply(self.target, 5, 7)[0], self.target[0])
        self.audio[400:800, 76:78] = 0.0
        self.assertFalse(self.build().report()['active'])

    def test_bar_alignment_uses_role_coverage_and_keeps_ambiguous_gaps(self):
        labels = [
            {'label': 'verse', 'start_seconds': 0, 'end_seconds': 1.5},
            {'label': 'break', 'start_seconds': 1.5, 'end_seconds': 2.5},
            {'label': 'verse', 'start_seconds': 2.5, 'end_seconds': 4},
            {'label': 'chorus', 'start_seconds': 5.5, 'end_seconds': 6.5},
        ]
        self.assertEqual(align(labels, [(0, 4), (4, 8), (5.5, 6.5)]).tolist(),
                         [ROLE_INDEX['verse'], ROLE_INDEX['unknown'], ROLE_INDEX['chorus']])


if __name__ == '__main__':
    unittest.main()
