import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from window_review import review


def _section(start, end, label='verse'):
    return dict(start_seconds=start, end_seconds=end, label=label)


class WindowReviewTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.labels = dict(seconds=48, rests=[], sections=[_section(0, 48)])
        self.composition = dict(difficulty=5, timing={})

    def measure(self, body, offset=0):
        for name, info in (('composition.json', self.composition), ('music-labels.json', self.labels)):
            (self.folder / name).write_text(json.dumps(info), encoding='utf-8')
        chart = f'&first={offset}\n&wholebpm=120\n&inote_5=\n(120){{4}}{body}E\n'
        (self.folder / 'maidata.txt').write_text(chart, encoding='utf-8-sig')
        result = review(self.folder)
        json.dumps(result, allow_nan=False)
        return result

    def test_uniform_chart_is_neutral_and_ignores_moved_planner_windows(self):
        before = self.measure('1,' * 96, offset=.25)
        self.composition.update(segments=[dict(start_seconds=3.2, begin_beat=7)],
                                transformer=dict(local_plan_windows=[dict(start=9.7)]))
        after = self.measure('1,' * 96, offset=.25)
        self.assertEqual(before, after)
        for grid in ('eight_beats', 'twelve_seconds'):
            report = before[grid]
            self.assertGreater(report['matched'], 0)
            self.assertEqual(report['delta']['mean'], 0)
            self.assertEqual(report['top'], [])
            self.assertEqual(report['matched'] + sum(report['excluded'].values()), report['total'])
        self.assertEqual(before['eight_beats']['points'][0]['seconds'], 4.25)
        self.assertEqual(before['twelve_seconds']['points'][0]['seconds'], 12.)
        self.assertEqual(before['twelve_seconds']['isolated']['matched'], 0)
        self.assertTrue(before['twelve_seconds']['points'][0]['near_other_grid'])
        self.assertGreater(before['eight_beats']['isolated']['matched'], 0)

    def test_detects_an_isolated_shift_and_matches_meter_phase(self):
        report = self.measure('1,' * 16 + '{8}' + 'B5,' * 160)['eight_beats']
        self.assertEqual(report['top'][0], 8.)
        point = next(p for p in report['points'] if p['seconds'] == 8.)
        self.assertEqual(point['controls'], [6., 10.])
        self.assertEqual(point['delta'], dict(family=1., density=.5, rhythm=1.,
                                              position=1., mean=.875))

    def test_uses_rendered_tempo_change_and_absolute_model_seconds(self):
        self.composition['timing'] = dict(bpm=120., offset=0.)
        result = self.measure('2,' * 16 + '(240)' + '2,' * 144, offset=.25)
        point = next(p for p in result['eight_beats']['points'] if p['beat'] == 24)
        self.assertEqual(point['seconds'], 10.25)
        at_twelve = result['twelve_seconds']['points'][0]
        self.assertEqual(at_twelve['seconds'], 12.)
        self.assertEqual(at_twelve['beat'], 31.)

    def test_omits_structural_boundaries_audio_rests_and_long_attack_gaps(self):
        self.labels['sections'] = [_section(0, 8), _section(8, 16), _section(16, 48, 'chorus')]
        self.labels['rests'] = [[11.8, 12.2]]
        self.composition['segments'] = [dict(start_seconds=19.8, end_seconds=20.1, silence=True)]
        events = ['1'] * 192
        events[91:96] = [''] * 5
        report = self.measure('{8}' + ','.join(events) + ',')['eight_beats']
        self.assertEqual(report['excluded']['section_change'], 2)
        self.assertEqual(report['excluded']['rest'], 2)
        self.assertEqual(report['excluded']['attack_gap'], 1)
        self.assertFalse({8., 12., 16., 20., 24.} & {p['seconds'] for p in report['points']})

    def test_no_invented_ring_position_for_centre_and_wrap_around_is_one_pad(self):
        result = self.measure('8,' * 16 + '1,' * 16 + 'C,' * 64)
        points = {p['seconds']: p for p in result['eight_beats']['points']}
        self.assertEqual(points[8.]['boundary']['position'], .25)
        self.assertIsNone(points[16.]['boundary']['position'])
        self.assertIsNone(points[16.]['delta']['position'])

    def test_empty_matches_stay_distinct_from_zero_and_cli_serializes(self):
        report = self.measure('{1}' + '3,' * 24)
        self.assertEqual(report['eight_beats']['matched'], 0)
        self.assertEqual(report['eight_beats']['delta'], {})
        cli = Path(__file__).with_name('window_review.py')
        process = subprocess.run([sys.executable, '-B', str(cli), str(self.folder), '--summary'],
                                 check=True, capture_output=True, text=True)
        self.assertNotIn('points', json.loads(process.stdout)['eight_beats'])


if __name__ == '__main__':
    unittest.main()
