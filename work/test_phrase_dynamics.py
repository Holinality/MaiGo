import json
import unittest

import numpy as np

from accent_priority import AccentProfile, FRAMES_PER_SECOND, note_role
from section_expression import build_section_expression


class PhraseDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((1600, 80), dtype=np.float32)
        self.audio[:, :64] = -.4
        self.audio[:, 43:64] = -.6
        self.audio[:, 76:78] = (.45, 3.1)
        self.labels = [dict(label='verse', start_seconds=0, end_seconds=8),
                       dict(label='chorus', start_seconds=8, end_seconds=16)]
        self.phrases = [dict(start_seconds=i, end_seconds=i+4, bpm=120)
                        for i in (0, 4, 8, 12)]
        self.evidence = np.zeros(len(self.audio), np.float32)
        self.target = np.full(16, .12, dtype=np.float32)
        self.target[:2] = np.log1p([2., 2.2])

    def build(self, fit=False):
        return build_section_expression(self.audio, self.labels, fit=fit, sample_rate=100,
                                        hop_length=1, phrases=self.phrases, evidence=self.evidence)

    def test_real_mel_units_distinguish_brightness_from_loudness(self):
        self.audio[800:, :64] += .1
        self.assertFalse(self.build().report()['active'])
        self.audio[800:, 43:64] += 6/80
        profile = self.build()
        self.assertAlmostEqual(profile.sections[1].band_tilt-profile.sections[0].band_tilt, 6/80)
        verse, chorus = profile.apply(self.target, 0, 4), profile.apply(self.target, 8, 12)
        np.testing.assert_array_equal(verse[:2], chorus[:2])
        self.assertGreater(chorus[8], verse[8])

    def test_loud_held_chord_uses_sustain_without_more_attacks(self):
        self.audio[800:, 77] += .5
        chorus = self.build().apply(self.target, 8, 12)
        np.testing.assert_array_equal(chorus[:2], self.target[:2])
        self.assertGreater(chorus[3], self.target[3])
        self.assertGreater(chorus[2], self.target[2])

    def test_more_distinct_transients_within_same_section_shape_the_answer(self):
        self.evidence[805:1200:100] = .9
        self.evidence[1205:1600:25] = .9
        profile = self.build()
        self.assertIs(profile.apply(self.target, 0, 4), self.target)
        first = profile.apply(self.target, 8, 12)
        answer = profile.apply(self.target, 12, 16)
        self.assertGreater(answer[0], first[0])
        self.assertGreater(answer[8], first[8])
        self.assertLess(answer[3], first[3])
        self.assertEqual(profile.section_key(8, 12), profile.section_key(12, 16))
        json.dumps(profile.report(), allow_nan=False)
        self.phrases[-1]['silence'] = True
        self.assertFalse(self.build().report()['active'])

    def test_fast_audio_pulse_limits_extra_motion_and_attack_boost(self):
        self.audio[800:, 76:78] = (.58, 3.5)
        slow = self.build().apply(self.target, 8, 12)
        self.phrases[2]['bpm'] = 240
        fast = self.build().apply(self.target, 8, 12)
        self.assertLess(fast[0], slow[0])
        self.assertLess(fast[10], slow[10])
        self.assertEqual(fast[8], slow[8])
        self.assertGreaterEqual(fast[1], fast[0])

    def test_fit_uses_real_phrase_duration_and_preserves_counts(self):
        self.audio[800:, 76:78] = (.58, 3.5)
        item = self.phrases[2]
        item.update(bpm=90, cells=[dict(beat='16'), dict(end_beat='24')], source_events=[{}]*32)
        profile = self.build(fit=True)
        busy = profile.apply(self.target, 8, 12)
        self.assertEqual(profile.report()['phrases'][2]['bpm'], 120)
        self.assertEqual(profile.report()['phrases'][2]['locked_attacks_per_second'], 8)
        item['source_events'] = [{}]*8
        sparse = self.build(fit=True).apply(self.target, 8, 12)
        np.testing.assert_array_equal(busy[:2], self.target[:2])
        self.assertLess(busy[10], sparse[10])
        self.assertLess(busy[2], sparse[2])
        np.testing.assert_array_equal(busy[4:8], sparse[4:8])


def event(token):
    return dict(beat='0', bpm=120, objects=[token])


class AcousticArticulationTests(unittest.TestCase):
    def setUp(self):
        self.audio = np.zeros((350, 80), np.float32)
        self.audio[:, 77] = 3.
        self.evidence = np.zeros(len(self.audio), np.float32)
        self.evidence[round(.5 * FRAMES_PER_SECOND)] = 1.
        self.clock = ((.5, 240.),)

    def test_slide_landing_over_phrase_boundary_uses_target_bpm(self):
        self.evidence[round(FRAMES_PER_SECOND)] = 1.
        profile = AccentProfile(self.audio, 0, .8, 120, self.clock, evidence=self.evidence)
        correct = [event('1-5[4:1]')]
        late = [event('1-5[2:1]')]
        self.assertLess(profile.configuration_cost(correct), profile.configuration_cost(late))
        self.assertEqual(profile.configuration_cost(correct),
                         profile.configuration_cost([event('1-5[8:1]-1[8:1]')]))
        self.assertEqual(profile.configuration_cost(correct),
                         profile.configuration_cost([event('1-5[4:1]*-4[4:1]')]))
        self.assertGreater(profile.configuration_cost([event('1-5[4:1]*-4[2:1]')]),
                           profile.configuration_cost(correct))
        self.assertEqual(profile.heads(late), self.clock)
        self.assertEqual(profile.grid_cost(correct), 0.)
        self.assertEqual(note_role('1h[1:0]', 120), (0., False))

    def test_hold_lift_on_decay_without_a_new_onset(self):
        self.audio[round(FRAMES_PER_SECOND):, 77] = .02
        for evidence in (self.evidence, np.zeros_like(self.evidence)):
            profile = AccentProfile(self.audio, 0, 2, 120, self.clock, evidence=evidence)
            correct = profile.configuration_cost([event('1h[2:1]')])
            self.assertLess(correct, profile.configuration_cost([event('1h[4:1]')]))
            self.assertLess(correct, profile.configuration_cost([event('1h[1:1]')]))

    def test_break_emphasis_can_distinguish_two_peaks_above_timing_clip(self):
        self.evidence[::7] = .6
        self.evidence[42] = 1.
        clock = ((42/FRAMES_PER_SECOND, 120.), (84/FRAMES_PER_SECOND, 120.))
        profile = AccentProfile(self.audio, 0, 2, 120, clock, evidence=self.evidence)
        self.assertEqual(profile.strength[42], profile.strength[84])
        self.assertLess(profile.configuration_cost([event('1b'), event('2')]),
                        profile.configuration_cost([event('1'), event('2b')]))


if __name__ == '__main__':
    unittest.main()
