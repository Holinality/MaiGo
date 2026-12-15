"""CPU-only tests for optional, time-local arrangement advice."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

import numpy as np

from music_arrangement import MusicPlan
from test_music_arrangement import BEATS, PULSE, phrase, timeline, variants


def instruction(intent, start=1., end=2.):
    return dict(intent=intent, start=start, end=end)


def guided(track, instructions, beats=BEATS):
    segment = dict(start_seconds=1., end_seconds=2.92, bpm=125)
    if beats is not None:
        segment['when_beats'] = beats
    return MusicPlan(track, [segment], [], 13.5, guidance=instructions)


class GuidanceTests(unittest.TestCase):
    def test_half_open_intervals_and_labels_leave_source_evidence_intact(self):
        track = timeline()
        raw = track.onsets.copy()
        guidance = [instruction('accent', 1., 1.36), instruction('soften', 1.36, 1.72),
                    instruction('no_touch', 1.36, 1.96)]
        plan = guided(track, guidance, beats=None)
        plain = guided(track, [])
        weighted = plan.when_evidence()
        self.assertGreater(weighted[100], plain.when_evidence()[100])
        self.assertLess(weighted[136], plain.when_evidence()[136])
        np.testing.assert_array_equal(weighted[172:], plain.when_evidence()[172:])
        np.testing.assert_array_equal(np.nonzero(weighted), np.nonzero(raw))
        np.testing.assert_array_equal(track.onsets, raw)
        self.assertFalse(plan.fixed)
        plan.segments[0]['when_beats'] = BEATS
        plan.bind_clocks()
        labels = plan.labels('audio', 'digest')
        self.assertEqual(labels['guidance'], guidance)
        self.assertEqual(json.loads(json.dumps(plan.guidance)), guidance)
        expected = [['accent'], ['soften', 'no_touch'], ['no_touch'], []]
        for key in ('anchors', 'landmarks'):
            self.assertEqual([item['guidance'] for item in labels[key]], expected)
        self.assertTrue(labels['anchors'][0]['guided_accent'])
        self.assertGreater(plan.fixed[0][0].target, plain.fixed[0][0].target)
        self.assertLess(plan.fixed[0][1].target, .60)
        self.assertEqual([g.cue for g in plan.fixed[0]], [g.cue for g in plain.fixed[0]])
        self.assertEqual(plan.fixed[0][2].target, plain.fixed[0][2].target)
        labels['guidance'][0]['end'] = 0.
        self.assertEqual(plan.guidance[0]['end'], 1.36)

    def test_softening_does_not_turn_neighbouring_frames_into_another_peak(self):
        track = timeline(((100, .90), (101, .86), (102, .75), (103, .70)))
        plan = guided(track, [instruction('soften', 1., 1.03)])
        weighted = plan.when_evidence()
        self.assertGreater(weighted[100], weighted[101])
        self.assertLess(weighted[101], .5)
        self.assertEqual(weighted[103], track.onsets[103])

    def test_no_quiet_or_weak_accent_and_no_additional_attacks(self):
        for track in [timeline(energy=.001), timeline(()), timeline(((100, .29),))]:
            plan = guided(track, [instruction('accent')])
            self.assertFalse(plan.priorities[0])
            self.assertFalse(any(g.guided_accent for g in plan.fixed[0]))
            self.assertEqual(len(variants(plan, phrase())), 1)
            self.assertEqual(plan.report([phrase()])['strong'], 0)
            np.testing.assert_array_equal(plan.when_evidence(), track.onsets)

    def test_single_requested_peak_uses_one_existing_plain_head_and_obeys_bans(self):
        track = timeline(((100, .48), (136, .57), (172, .30)))
        plain = guided(track, [])
        plan = guided(track, [instruction('accent')])
        row = phrase()
        before = deepcopy(row)
        self.assertEqual(len(variants(plain, row)), 1)
        options = variants(plan, row)
        self.assertEqual(len(options), 2)
        candidate = options[1][1]
        expected = deepcopy(row['events'])
        expected[1]['objects'] = ['8b']
        self.assertEqual(candidate['events'], expected)
        self.assertEqual(row, before)
        self.assertLess(plan.cost(0, candidate), plan.cost(0, row))
        self.assertGreater(plan.cost(0, row), plain.cost(0, row))
        self.assertEqual(len(variants(plan, row, banned=[candidate['id']])), 1)
        for head in ['8/4', '8h[4:1]', '8-4[4:1]', 'A8', '8x']:
            with self.subTest(head=head):
                self.assertEqual(len(variants(plan, phrase(f'1 {head} 2 7'))), 1)

    def test_pulse_selects_requested_hit_and_softened_group_has_no_break_pressure(self):
        beats = ('0', '1', '2')
        plain = guided(timeline(PULSE), [], beats)
        marked = guided(timeline(PULSE), [instruction('accent', 1., 1.48)], beats)
        row = phrase('1 8 2', beats)
        self.assertEqual(variants(plain, row)[1][1]['music_accent']['indices'], [1])
        self.assertEqual(variants(marked, row)[1][1]['music_accent']['indices'], [0])
        soft = guided(timeline(), [instruction('soften')])
        self.assertTrue(soft.groups)
        self.assertFalse(soft.priorities[0])
        self.assertFalse(soft.reserve(0, [phrase()], [0]))
        self.assertEqual(len(variants(soft, phrase())), 1)
        self.assertLess(soft.cost(0, phrase()), soft.cost(0, phrase('1b 8b 2b 7b')))
        self.assertEqual(soft.report([phrase()])['missed'], 0)
        partial = guided(timeline(), [instruction('soften', 1.36, 1.72)])
        self.assertEqual(variants(partial, phrase())[1][1]['music_accent']['indices'], [0, 2, 3])
        free = guided(timeline(), [instruction('soften')], beats=None)
        self.assertEqual(free.report([None])['skipped'], 0)

    def test_locked_fit_rapid_entrance_overrides_guidance_and_clock_is_immutable(self):
        segments = [dict(start_seconds=.52, end_seconds=1., bpm=125,
                         source_events=[dict(start='23/25')]),
                    dict(start_seconds=1., end_seconds=2.92, bpm=125,
                         source_events=[dict(start=t) for t in ('1', '34/25', '43/25', '49/25')])]
        original = deepcopy(segments)
        plan = MusicPlan(timeline(), segments, [], 13.5, guidance=[instruction('accent')])
        self.assertTrue(plan.fixed[1][0].rapid)
        self.assertFalse(plan.fixed[1][0].guided_accent)
        self.assertLess(plan.fixed[1][0].target, .6)
        self.assertTrue(plan.fixed[1][1].guided_accent)
        self.assertEqual(segments, original)
        for i, segment in enumerate(segments):
            self.assertEqual([g.cue.seconds for g in plan.fixed[i]],
                             [float(Fraction(e['start'])) for e in segment['source_events']])
        rapid = guided(timeline(((100, .88),)), [instruction('accent')], beats=('0', '1/6'))
        self.assertEqual(len(variants(rapid, phrase('1 8', ('0', '1/6')))), 1)

    def test_no_touch_and_sustain_only_rank_existing_gestures(self):
        track = timeline(())
        touch = phrase('A1 8 2 7')
        hold = phrase('1h[8:1] 8 2 7')
        slide = phrase('1-5[8:1] 8 2 7')
        plain = guided(track, [])
        no_touch = guided(track, [instruction('no_touch', 1., 1.36)])
        sustain = guided(track, [instruction('sustain', 1., 1.36)])
        self.assertGreater(no_touch.cost(0, touch), plain.cost(0, touch))
        self.assertEqual(no_touch.cost(0, phrase()), plain.cost(0, phrase()))
        self.assertLess(sustain.cost(0, hold), sustain.cost(0, phrase()))
        self.assertLess(sustain.cost(0, slide), sustain.cost(0, phrase()))
        self.assertEqual(len(variants(sustain, phrase())), 1)
        self.assertEqual(len(variants(no_touch, touch)), 1)

    def test_mirror_credit_only_applies_to_an_existing_answer_inside_the_interval(self):
        beats = tuple(map(str, range(8)))
        row = phrase('1 2 3 4 8 7 6 5', beats)
        segment = dict(start_seconds=0., end_seconds=3.84, bpm=125, when_beats=beats)
        def plan(start, end):
            return MusicPlan(timeline(()), [segment], [], 13.5,
                             guidance=[instruction('mirror', start, end)])
        a = plan(0., 1.92)
        echo = plan(1.92, 2.88)
        mirrored = dict(row, abac_style='echo_mirror')
        returned = dict(row, bar_return=dict(placement='left_right', attacks=4))
        self.assertLess(a.cost(0, returned), a.cost(0, row))
        self.assertEqual(echo.cost(0, returned), echo.cost(0, row))
        self.assertEqual(a.cost(0, mirrored), a.cost(0, row))
        self.assertLess(echo.cost(0, mirrored), echo.cost(0, row))
        for other in [dict(row, abac_style='rotation_180'), dict(row, geometry={'mirror': True})]:
            self.assertEqual(echo.cost(0, other), echo.cost(0, row))
        self.assertEqual(len(variants(echo, row)), 1)
        # A Fit donor can have a different native rhythm. The answer is
        # located by the locked source beat, including its absolute origin.
        locked = dict(start_seconds=0., end_seconds=3.84, bpm=125, begin_beat='12',
                      source_events=[dict(beat=str(12+i), start=str(Fraction(12*i,25)))
                                     for i in range(8)])
        fit = MusicPlan(timeline(()), [locked], [], 13.5,
                        guidance=[instruction('mirror', 1.92, 2.88)])
        native = phrase('1 2 3 4 8 7 6 5', tuple(str(Fraction(i,2)) for i in range(8)))
        self.assertLess(fit.cost(0, dict(native, abac_style='echo_mirror')), fit.cost(0, native))


if __name__ == '__main__':
    unittest.main()
