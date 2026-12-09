from hashlib import sha256
import unittest

from chart_geometry_v4 import transform_text
from chart_scoring import score_chart


def chart(notes, prefix='(120){4}', offset='0'):
    return f'&first={offset}\n&inote_5={prefix}{notes},E\n'


class ChartScoringTests(unittest.TestCase):
    def test_d8_chord_order_and_equivalent_slide_durations(self):
        source = '1/3,1-4b[4:1]*-6[8:1],D3,5h[4:1],7'
        rotated = transform_text('3/1,1-6[16:2]*-4b[8:2],D3,5h[8:2],7', 3, True)
        result = score_chart(chart(rotated), 5, references={'source': chart(source)})
        reference = result['configuration']['references']['source']
        self.assertEqual(reference['timed']['shared_windows'], 2)
        self.assertEqual(reference['timed']['overlap_score'], 100)
        self.assertEqual(reference['geometry']['overlap_score'], 100)

    def test_geometry_can_match_when_rhythm_and_duration_differ(self):
        reference = chart('1,3,4h[4:1],5')
        candidate = chart('1,,3,4h[2:1],5', offset='1.0')
        result = score_chart(candidate, 5, references={'source': reference})
        similarity = result['configuration']['references']['source']
        self.assertEqual(similarity['geometry']['overlap_score'], 100)
        self.assertEqual(similarity['timed']['overlap_score'], 0)

    def test_repetition_detected_across_rotated_motifs_without_double_counting_reference(self):
        motif = '1,3,5,7'
        source = chart(motif)
        candidate = chart(f'{motif},{"," * 8}{transform_text(motif, 1)}')
        result = score_chart(candidate, 5, references={'source': source})
        configs = result['configuration']
        self.assertEqual(configs['windows'], 2)
        self.assertEqual(configs['repeated_timed_windows'], 1)
        self.assertEqual(configs['top_repetitions'][0]['occurrences'], 2)
        self.assertEqual(result['dimensions']['configuration_variety']['score'], 50)
        self.assertEqual(configs['references']['source']['timed']['overlap_score'], 50)
        self.assertEqual(configs['references']['source']['timed']['candidate_coverage'], 100)

    def test_audio_and_calibration_scores_report_what_was_measured(self):
        text = chart('1,2,3,4', offset='0.05')
        reference = {'count': 30, 'q05': [0.] * 16, 'q95': [2.] * 16}
        manifest = {'bands_by_type': {'dx': {'13': reference}}}
        result = score_chart(text, 5, manifest=manifest, level=13.1, onset_times=[0., .5, 1.55])
        self.assertEqual(result['dimensions']['onset_alignment']['matched_attacks'], 3)
        self.assertEqual(result['dimensions']['onset_alignment']['score'], 75)
        self.assertEqual(result['dimensions']['difficulty_profile']['reference_charts'], 30)
        self.assertEqual(result['score_basis'], [
            'configuration_variety', 'difficulty_profile', 'onset_alignment',
            'human_likeness',
        ])
        self.assertEqual(result['schema'], 'mct-chart-score/2-human-calibrated')
        self.assertIn('human_likeness', result['dimensions'])
        self.assertLessEqual(result['score'], 72)
        standard = score_chart(text, 5, manifest=manifest, level=13.1, chart_type='standard')
        self.assertIsNone(standard['dimensions']['difficulty_profile'])

    def test_small_sample_and_missing_or_mismatched_gate_remain_unverified(self):
        text = chart('1,2,3')
        validation = dict(passed=True, static_count=0, dynamic_count=0, parse_errors=0,
                          content_sha256=sha256(text.encode()).hexdigest())
        result = score_chart(text, 5, validation=validation)
        self.assertIsNotNone(result['score'])
        self.assertLessEqual(result['score'], 72)
        self.assertLessEqual(result['score'], 58)
        self.assertEqual(result['playability']['state'], 'passed')
        changed = score_chart(text + '\n', 5, validation=validation)
        self.assertEqual(changed['playability']['state'], 'unverified')
        short_reference = score_chart(chart('1,2,3,4'), 5, references={'short': text})
        self.assertIsNone(short_reference['configuration']['references']['short']['timed']['overlap_score'])

    def test_one_acoustic_peak_cannot_match_multiple_attacks_in_diagnostic(self):
        text = chart('1,2,3', prefix='(240){32}')
        result = score_chart(text, 5, onset_times=[.03125])
        alignment = result['dimensions']['onset_alignment']
        self.assertEqual(alignment['score'], 100)
        for tolerance in ('25', '50'):
            report = alignment['one_to_one_acoustic_by_tolerance_ms'][tolerance]
            self.assertEqual(report, dict(pairs=1, precision=.333333, recall=1., f1=.5))


if __name__ == '__main__':
    unittest.main()
