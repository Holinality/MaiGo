import tempfile
import unittest
from pathlib import Path

from mct_game_versions import parse_game_version, phrase_supported, version_violation, verify_chart_version
from quality_gate import publish_candidate


class GameVersionTests(unittest.TestCase):
    def assert_rule_boundary(self, token, version):
        self.assertIsNotNone(version_violation(token, 181, version - 1))
        self.assertIsNone(version_violation(token, 181, version))

    def test_touch_and_touch_hold_positions(self):
        self.assert_rule_boundary('C', 13)
        self.assert_rule_boundary('Ch[4:1]', 13)
        self.assert_rule_boundary('B4', 13)
        self.assert_rule_boundary('A4', 19)
        self.assert_rule_boundary('D3', 19)
        self.assert_rule_boundary('B4h[4:1]', 24)
        self.assert_rule_boundary('D3h[4:1]', 24)

    def test_slide_shapes_head_and_track_modifiers(self):
        self.assertIsNone(version_violation('1-5[8:1]', 181, 0))
        self.assert_rule_boundary('1p5[8:1]', 3)
        self.assert_rule_boundary('1>5[8:1]', 3)
        self.assert_rule_boundary('1w5[8:1]', 6)
        self.assert_rule_boundary('1b-5[8:1]', 6)
        self.assert_rule_boundary('1<6[8:1]*>4[8:1]', 6)
        self.assert_rule_boundary('1x-5[8:1]', 13)
        self.assert_rule_boundary('1bx-5[8:1]', 19)
        self.assert_rule_boundary('1-5b[8:1]', 19)
        self.assert_rule_boundary('1-5-1[4:1]', 19)
        self.assert_rule_boundary('1bh[4:1]', 19)

    def test_complete_candidate_is_skipped_without_mutation(self):
        events = [{'beat':'0', 'bpm':181, 'objects':['1','D3h[4:1]']}]
        self.assertFalse(phrase_supported(events, 23))
        self.assertTrue(phrase_supported(events, 24))
        self.assertEqual(events[0]['objects'], ['1','D3h[4:1]'])

    def test_export_rejects_incompatible_slots_and_duplicate_header(self):
        chart = '&versionid=12\n&version=FiNALE\n&inote_5=(181){4}1,,E\n'
        self.assertEqual(verify_chart_version(chart, 5, 12)['slots'], [5])
        combined = chart + '&inote_6=(181){4}C,,E\n'
        self.assertRaisesRegex(ValueError, '难度槽 6', verify_chart_version, combined, 5, 12)
        self.assertRaisesRegex(ValueError, '重复', verify_chart_version, '&versionid=26\n'+chart, 5, 12)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'maidata.txt'
            result = publish_candidate(combined, output, 5, output, contract={'game_version':12})
            self.assertFalse(result['passed'])
            self.assertEqual(result['failure_kind'], 'candidate')
            self.assertIn('Touch', result['checker_error'])
            self.assertFalse(output.exists())

    def test_game_version_name_and_zero_id(self):
        self.assertEqual(parse_game_version('  prism plus '), 24)
        self.assertEqual(parse_game_version('0'), 0)
        self.assertRaises(ValueError, parse_game_version, 27)
