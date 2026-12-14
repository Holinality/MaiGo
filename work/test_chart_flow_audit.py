import unittest

from chart_flow_audit import audit_chart, rhythm_counts
from hand_flow import HandFlow


def audit(body, offset=0):
    return audit_chart(f'&first={offset}\n&inote_5=(120){{4}}{body},E\n')


class ChartFlowAuditTests(unittest.TestCase):
    def test_real_clock_offset_tempo_change_and_silent_bar(self):
        result = audit('1/5,2,,,{1},(240){4}C,2h[4:1],3-7[4:1],4', .25)
        self.assertEqual([b['attacks'] for b in result['bars']], [2, 0, 4])
        self.assertEqual(result['bars'][0]['objects'], 3)
        self.assertEqual(result['bars'][0]['each'], 1)
        self.assertEqual(result['bars'][2]['touches'], 1)
        self.assertEqual(result['bars'][2]['slides'], 1)
        self.assertEqual(result['bars'][2]['holds'], 1)
        self.assertEqual(result['rhythm']['attacks'], 6)

    def test_all_warnings_are_returned_in_time_order_and_default_report_stays_short(self):
        note = '1/3/5'
        result = audit(','.join([note] * 8), .25)
        hand = result['hand']
        self.assertEqual([p['start_seconds'] for p in hand['timeline']], [.25 + i / 2 for i in range(8)])
        row = dict(id=1, events=[dict(beat=str(i), bpm=120, objects=note.split('/')) for i in range(8)])
        seg = dict(start_seconds=.25, end_seconds=4.25, bpm=120)
        report = HandFlow(performance=True).report([seg], [row])['performance']
        self.assertEqual(len(report['highest_pressure']), 5)
        self.assertEqual(report['by_reason'], hand['by_reason'])

    def test_echoes_match_note_flags_chords_and_changed_ending(self):
        result = audit('3/5h[4:1],4,1,2,4h[4:1]/6,5,8,3,4/7-3[8:1],6x,1,2,8/3-7[8:1],2x,5,6')
        self.assertEqual(result['exact_echoes'], [
            dict(start_beat=0, style='left_right', changed_ending=True),
            dict(start_beat=8, style='rotation_180', changed_ending=False)])
        self.assertFalse(audit('3,4,1,2,6x,5,8,3')['exact_echoes'])
        self.assertFalse(audit('3,4,1,2,6,5,8')['exact_echoes'])

    def test_fractional_clocks_are_never_snapped(self):
        report = rhythm_counts([dict(beat=b) for b in ('1/6', '1/4', '1/3', '47/6', '8')])
        self.assertEqual(report, dict(attacks=5, off_sixteenth=3, third_or_sixth=3, different_bins=1))

    def test_invalid_extreme_bar_count(self):
        with self.assertRaises(ValueError):
            audit('{0.000001}1')
