from fractions import Fraction
from types import SimpleNamespace
import unittest

import numpy as np

from section_expression import anchor_section_repeats, build_section_expression
from structure_analyzer_v041 import ROLE_INDEX, align, dominant_role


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

    def test_missing_roles_preserve_acoustic_arc_without_inventing_chorus(self):
        audio = np.zeros((2400, 80), dtype=np.float32)
        audio[:1600, :64] = -12.
        audio[:800, 76:78] = (.1, .35)
        audio[800:1600, 76:78] = (.48, .95)
        labels = [{'label': 'unknown', 'start_seconds': 0., 'end_seconds': 24.}]
        expression = build_section_expression(audio, labels, sample_rate=100, hop_length=1)
        self.assertGreater(expression.apply(self.target, 8, 12)[0],
                           expression.apply(self.target, 0, 4)[0])
        self.assertIs(expression.apply(self.target, 16, 20), self.target)
        self.assertEqual({span['label'] for span in expression.report()['sections']}, {'unknown'})
        self.assertEqual({span['evidence'] for span in expression.report()['sections']}, {'acoustic_only'})
        self.assertIsNone(expression.section_key(6, 10))
        labels[0]['label'] = 'verse'
        explicit = build_section_expression(audio, labels, sample_rate=100, hop_length=1)
        self.assertEqual({span['label'] for span in explicit.report()['sections']}, {'verse'})
        self.assertEqual({span['evidence'] for span in explicit.report()['sections']}, {'acoustic_only'})

    def test_intro_break_and_outro_keep_measured_roles(self):
        self.audio[300:600, 76:78] = (.06, .35)
        labels = [
            dict(label='intro', start_seconds=0, end_seconds=3),
            dict(label='break', start_seconds=3, end_seconds=6),
            dict(label='outro', start_seconds=6, end_seconds=8),
        ]
        expression = build_section_expression(self.audio, labels, sample_rate=100, hop_length=1)
        self.assertEqual([span['label'] for span in expression.report()['sections']],
                         ['intro', 'break', 'outro'])
        self.assertLess(expression.bias_for(3, 6), expression.bias_for(0, 3))

    def test_recurring_chorus_recovers_the_matching_position_with_audio_evidence(self):
        from mct_v4_core import HOP, SR, section_hypotheses

        rate = SR / HOP
        seconds = np.arange(round(28 * rate)) / rate
        audio = np.zeros((len(seconds), 80), dtype=np.float32)
        audio[:, 64] = 1.
        audio[:, 77] = .6
        phrase = np.floor(seconds / 4)
        first_half = seconds % 4 < 2
        audio[first_half == np.isin(phrase, (0, 1, 5)), 76] = .7
        labels = [
            dict(label='chorus', start_seconds=0, end_seconds=8),
            dict(label='verse', start_seconds=8, end_seconds=20),
            dict(label='chorus', start_seconds=20, end_seconds=28),
        ]
        segments = section_hypotheses(audio, 120, 0)
        for segment in segments:
            segment['semantic_label'] = dominant_role(labels, segment['start_seconds'], segment['end_seconds'])
        self.assertEqual(segments[5]['repeated_from'], 2)
        self.assertEqual(segments[2]['semantic_label'], 'verse')

        anchor_section_repeats(audio, segments, labels, rate=rate)
        self.assertEqual(segments[5]['repeated_from'], 0)
        self.assertEqual(segments[5]['repeat_evidence'], 'label_phase_acoustics')
        self.assertNotIn('repeat_evidence', segments[6])

    def test_echo_prefers_a_related_gesture_at_new_rhythm_to_an_unrelated_pattern(self):
        from phrase_configuration import configuration_reuse_cost, phrase_motifs

        def motif(beats, notes):
            return phrase_motifs(dict(events=[dict(beat=beat, objects=[note])
                                            for beat, note in zip(beats, notes)]))

        original = motif(('0', '1', '2', '3'), '1234')
        variation = motif(('0', '1/2', '2', '3'), '1234')
        unrelated = motif(('0', '1/2', '2', '3'), '1414')
        self.assertLess(configuration_reuse_cost(variation, (), original),
                        configuration_reuse_cost(unrelated, (), original))

    def test_production_sequence_balances_fit_configuration_inside_chorus(self):
        from generate_mct_v4 import sequence_plan

        audio = np.zeros((1600, 80), dtype=np.float32)
        audio[:, :64] = -12.
        audio[:800, 76:78] = (.09, .35)
        audio[800:, 76:78] = (.5, 1.)
        expression = build_section_expression(audio, [
            dict(label='verse', start_seconds=0, end_seconds=8),
            dict(label='chorus', start_seconds=8, end_seconds=16),
        ], fit=True, sample_rate=100, hop_length=1)
        base = np.zeros(16, dtype=np.float32)
        base[2] = .125
        phrase_beats = (0, 2, 4, 6)
        sections = [dict(start_seconds=s, end_seconds=s+4, bpm=120, begin_beat=s*2,
                         source_events=[dict(beat=s*2+b) for b in phrase_beats])
                    for s in (0, 4, 8, 12)]

        def row(key, slide=False):
            stats = base.copy()
            stats[2] = .25 if slide else 0.
            notes = ('1', '4', '7-3[8:1]' if slide else '7', '2')
            return dict(id=key, song=key, motif=key, y=stats,
                        events=[dict(beat=str(b), objects=[note]) for b, note in zip(phrase_beats, notes)])

        candidates = {0: [(0., row('verse-1'))], 4: [(0., row('verse-2'))],
                      8: [(0., row('chorus-1'))],
                      12: [(0., row('chorus-flat')), (.02, row('chorus-answer', slide=True))]}
        producer = SimpleNamespace(
            band=None, chart_type='dx', ys=np.full(16, .1), transition_risk=lambda a,b: 0.,
            shortlist=lambda audio,start,end,bpm,**kw: (candidates[start], expression.apply(base, start, end)),
        )
        before, _ = sequence_plan(producer, audio, sections, {}, 1)
        producer.section_expression = expression
        after, _ = sequence_plan(producer, audio, sections, {}, 1)
        self.assertEqual(before[-1]['id'], 'chorus-flat')
        self.assertEqual(after[-1]['id'], 'chorus-answer')
        for chosen, phrase in zip(after, sections):
            absolute = [Fraction(event['beat']) + phrase['begin_beat'] for event in chosen['events']]
            self.assertEqual(absolute, [cell['beat'] for cell in phrase['source_events']])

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
