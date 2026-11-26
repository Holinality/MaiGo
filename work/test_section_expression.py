import unittest

import numpy as np

from section_expression import build_section_expression


class SectionExpressionTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((1000, 80), dtype=np.float32)
        self.audio[:400, 76:78] = (0.12, 0.55)
        self.audio[400:800, 76:78] = (0.43, 1.10)
        self.labels = [
            {'label': 'verse', 'start_seconds': 0, 'end_seconds': 4},
            {'label': 'chorus', 'start_seconds': 4, 'end_seconds': 8},
            {'label': 'unknown', 'start_seconds': 8, 'end_seconds': 10},
        ]
        self.target = np.full(16, 0.4, dtype=np.float32)

    def build(self, fit=False):
        return build_section_expression(self.audio, self.labels, fit=fit, sample_rate=100, hop_length=1)

    def test_bounded_contour_and_interpolated_boundary(self):
        expression = self.build()
        verse = expression.apply(self.target, 1, 3)
        chorus = expression.apply(self.target, 5, 7)
        self.assertGreater(chorus[0], self.target[0])
        self.assertLess(verse[0], self.target[0])
        self.assertGreater(chorus[2], verse[2])
        self.assertLessEqual(float(chorus[0] - self.target[0]), 0.100001)
        self.assertLessEqual(float(chorus[2] - self.target[2]), 0.022001)
        np.testing.assert_array_equal(chorus[3:], self.target[3:])
        np.testing.assert_array_equal(expression.apply(self.target, 3, 5), self.target)
        np.testing.assert_array_equal(expression.apply(self.target, 7.5, 9.5), self.target)
        np.testing.assert_array_equal(self.target, np.full(16, 0.4, dtype=np.float32))

    def test_quiet_chorus_not_forced_to_increase(self):
        self.audio[:800, 76:78] = self.audio[:800, 76:78][::-1].copy()
        expression = self.build()
        self.assertLess(expression.apply(self.target, 5, 7)[0], self.target[0])

    def test_spectral_balance_breaks_equal_loudness_tie(self):
        self.audio[:800, 76:78] = (0.2, 0.8)
        self.audio[:400, :21] = -5.0
        self.audio[:400, 21:43] = -20.0
        self.audio[:400, 43:64] = -80.0
        self.audio[400:800, :21] = -80.0
        self.audio[400:800, 21:43] = -20.0
        self.audio[400:800, 43:64] = -5.0
        expression = self.build()
        chorus = expression.apply(self.target, 5, 7)
        verse = expression.apply(self.target, 1, 3)
        self.assertGreater(chorus[0], verse[0])
        sections = expression.report()['sections']
        self.assertGreater(sections[1]['band_tilt'], sections[0]['band_tilt'])

    def test_equal_activity_and_fit_are_neutral(self):
        comparable = self.audio.copy()
        self.audio[400:800, 76:78] = self.audio[:400, 76:78]
        self.assertFalse(self.build().report()['active'])
        self.audio = comparable
        self.assertFalse(self.build(fit=True).report()['active'])
        self.assertIs(self.build(fit=True).apply(self.target, 5, 7), self.target)

    def test_silence_and_unknown_remain_neutral(self):
        self.audio[400:800, 76:78] = 0.0
        expression = self.build()
        self.assertIs(expression.apply(self.target, 5, 7), self.target)
        self.assertIs(expression.apply(self.target, 8, 10), self.target)


if __name__ == '__main__':
    unittest.main()
