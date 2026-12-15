"""Regression checks for source identity and exact Fit attack positions."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from chart_schema_v3 import parse_chart
from fit_input import describe_fit_input, verify_fit_clock


CHART = ('&title=同名曲\n&first=0.4\n&first_5=0\n&des=默认\n&des_5=原作者\n&lv_5=13+\n'
         '&inote_5=(188){1},{64},{4},,,{16},,4x,5x,(181){8}1/7,(165){4}6,E\n'
         '&inote_6=(180){4}1,2,3,E\n')


class FitInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / 'maidata.txt'
        self.audio = Path(tmp.name) / 'track.mp3'
        self.source.write_bytes(CHART.replace('\n', '\r\n').encode('utf-8-sig'))
        self.audio.write_bytes(b'original sample')
        self.cells = parse_chart(CHART, 5)

    def describe(self, cells=None):
        return describe_fit_input(self.source, self.audio, 5, self.cells if cells is None else cells)

    def test_original_bytes_and_per_slot_origin_preserve_short_pickup(self):
        info = json.loads(json.dumps(self.describe(), allow_nan=False))
        self.assertEqual(info['designer'], '原作者')
        self.assertEqual(info['source_level'], '13+')
        self.assertEqual(info['source_offset'], 0.)
        self.assertEqual(info['applied_offset'], 0.)
        self.assertEqual(info['attacks'], 4)
        self.assertEqual(info['cells'], len(self.cells))
        self.assertEqual(info['source_first_attack'], float(Fraction(121,16) * 60 / 188))
        self.assertEqual(info['last_attack'], float(Fraction(self.cells[-1]['start'])))
        self.assertEqual(info['source_clock_sha256'], info['clock_sha256'])
        for key, path in [('audio',self.audio), ('source',self.source)]:
            self.assertEqual(info[key + '_path'], str(path.resolve()))
            self.assertEqual(info[key + '_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_same_title_different_files_and_same_rhythm_report_separately(self):
        first = self.describe()
        self.source.write_text(CHART.replace('4x,5x', '6,8'), encoding='utf8')
        self.audio.write_bytes(b'other sample')
        second = self.describe()
        self.assertEqual(first['title'], second['title'])
        self.assertNotEqual(first['audio_sha256'], second['audio_sha256'])
        self.assertNotEqual(first['source_sha256'], second['source_sha256'])
        self.assertEqual(first['clock_sha256'], second['clock_sha256'])

    def test_override_is_recorded_once_and_later_absolute_shift_is_rejected(self):
        adjusted = CHART.replace('&first_5=0', '&first_5=0.02')
        active = parse_chart(adjusted, 5)
        info = self.describe(active)
        self.assertEqual(info['offset_delta'], .02)
        self.assertAlmostEqual(info['first_attack'] - info['source_first_attack'], .02)
        self.assertNotEqual(info['clock_sha256'], info['source_clock_sha256'])
        verify_fit_clock(active, adjusted, 5)
        with self.assertRaisesRegex(ValueError, '绝对时间'):
            verify_fit_clock(self.cells, adjusted, 5)
        with self.assertRaisesRegex(ValueError, '绝对时间'):
            verify_fit_clock(self.cells, CHART.replace('&first_5=0', '&first_5=0.0000000000001'), 5)

    def test_source_drift_and_export_drift_both_fail_with_same_first_and_last(self):
        original = '&first=0\n&inote_5=(120){4}1,2,3,E\n'
        changed = '&first=0\n&inote_5=(120){8}1,{8}2,{4},3,E\n'
        self.source.write_text(original, encoding='utf8')
        with self.assertRaisesRegex(ValueError, '第 2 个'):
            self.describe(parse_chart(changed, 5))
        with self.assertRaisesRegex(ValueError, '第 2 个'):
            verify_fit_clock(parse_chart(original, 5), changed, 5)

    def test_replacement_gestures_pass_but_missing_attacks_and_tempo_drift_fail(self):
        verify_fit_clock(self.cells, CHART.replace('4x,5x', '4/6,8').replace('1/7', '2'), 5)
        with self.assertRaisesRegex(ValueError, '数量'):
            verify_fit_clock(self.cells, CHART.replace('4x,5x', '4x,'), 5)
        with self.assertRaisesRegex(ValueError, '绝对时间'):
            verify_fit_clock(self.cells, CHART.replace('(181)', '(188)'), 5)
        with self.assertRaisesRegex(ValueError, '没有有效采音点'):
            verify_fit_clock([], CHART, 5)


if __name__ == '__main__':
    unittest.main()
