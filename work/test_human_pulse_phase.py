import copy
import unittest

from chart_schema_v3 import parse_chart
from human_likeness import _pulse_score


def chart(body):
    return parse_chart('&first=0.02\n&inote_5=(188)' + body + 'E\n', 5)


class PulsePhaseTests(unittest.TestCase):
    def test_timing_rest_preserves_pickup_and_tempo_changes(self):
        # The first two notes are a pickup at 7.5 and 7.75 corrected beats.
        notes = '{4},,,{16},,6,5,{8}1,2,3,4,(181)5,6,(165)7,8,1,2,'
        cells = chart('{1},{64},' + notes)
        before = copy.deepcopy(cells)
        adjusted = _pulse_score(cells)
        reference = _pulse_score(chart('{1},' + notes))
        self.assertEqual(adjusted['phase_offset_beats'], 1 / 16)
        self.assertEqual(adjusted['phase_families'], {'half': 6, 'quarter': 1, 'strong': 5})
        self.assertEqual(adjusted['score'], reference['score'])
        self.assertEqual(cells, before)

    def test_true_offbeat_stays_offbeat_with_and_without_padding(self):
        for padding in ('', '{64},'):
            for rest, family in (('{8},', 'half'), ('{16},', 'quarter'), ('{32},', 'eighth')):
                with self.subTest(padding=padding, rest=rest):
                    cells = chart(padding + rest + '{4}' + '2,' * 12)
                    self.assertEqual(_pulse_score(cells)['phase_families'], {family: 12})

    def test_fine_grid_and_inconsistent_phase_are_not_realigned(self):
        for body in (
            '{64},' + '1,' + ',' * 15 + '{4}' + '1,' * 10,
            '{64},{4}' + '1,' * 10 + '{64},' + '{4}' + '2,' * 10,
            '{64},{4}' + '1,' * 4,
            '{4}1,{64},{4}' + '2,' * 10,
        ):
            with self.subTest(body=body):
                report = _pulse_score(chart(body))
                self.assertEqual(report['phase_offset_beats'], 0.)
                self.assertGreater(report['phase_families']['complex'], 0)


if __name__ == '__main__':
    unittest.main()
