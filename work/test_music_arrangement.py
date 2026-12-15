"""Small synthetic, CPU-only checks of audio cues and pre-audit phrasing."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from music_arrangement import MusicPlan, acoustic_groups
from music_labels import MusicTimeline, mert_changes, stem_envelopes
from tempo_playability import TempoGuard
from when_what_where import geometry_key


# At 125 BPM one beat occupies exactly 48 frames on this synthetic clock.
RHYTHM = ((100, .91), (136, .84), (172, .87), (196, .81))
PULSE = ((100, .83), (148, .99), (196, .87))
BEATS = ('0', '3/4', '3/2', '2')


def timeline(attacks=RHYTHM, *, energy=.6, stems=None, mert=None):
    audio = np.zeros((400, 78), dtype=np.float32)
    audio[:, 77] = energy
    onsets = np.zeros(len(audio))
    for frame, strength in attacks:
        onsets[frame] = strength
    return MusicTimeline(audio, onsets, 100, stems=stems, mert=mert)


def plan_for(track, beats=None, role='chorus'):
    segment = dict(start_seconds=1., end_seconds=2.92, bpm=125)
    if beats is not None:
        segment['when_beats'] = beats
    sections = [dict(start_seconds=0., end_seconds=4., label=role)]
    return MusicPlan(track, [segment], sections, 13.5)


def phrase(notes='1 8 2 7', beats=BEATS, identity='donor'):
    tokens = notes.split()
    assert len(tokens) == len(beats)
    events = [dict(beat=beat, bpm=125, objects=group.split('/'))
              for beat, group in zip(beats, tokens)]
    return dict(id=identity, events=events, beats=4)


def variants(plan, row, *, banned=(), guard=None, version=26):
    composer = SimpleNamespace(tempo_guard=guard or TempoGuard(plan.segments, 13.5),
                               game_version=version, risk_weight=0.)
    return plan.alternatives(0, [(1., row)], composer, set(banned))


class AudioEvidenceTests(unittest.TestCase):
    def test_audio_only_detects_syncopation_across_quieter_intervening_hits(self):
        sound = timeline(RHYTHM + ((121, .42), (155, .51), (184, .40)))
        plan = plan_for(sound)
        self.assertEqual(plan.groups, [('3+3+2', (1., 1.36, 1.72, 1.96))])
        labels = plan.labels('audio', 'digest')
        self.assertEqual(labels['anchors'], [])
        self.assertEqual(labels['audio_sha256'], 'digest')
        self.assertEqual([p['group'] for p in labels['landmarks']],
                         ['3+3+2', None, '3+3+2', None, '3+3+2', None, '3+3+2'])
        self.assertTrue(all(p['section'] == 'chorus' for p in labels['landmarks']))
        json.dumps(labels, allow_nan=False)
        self.assertFalse(acoustic_groups(sound.landmarks, lambda _: 188))

    def test_weak_drum_resolution_is_allowed_but_missing_or_unrelated_hit_is_not(self):
        # A supported, softer last hit has no broadband transient tag.
        stems = np.zeros((400, 10), dtype=np.float32)
        for frame, _ in RHYTHM[:3]:
            stems[frame, :2] = 1.
        stems[196, 1] = .85
        weak = RHYTHM[:3] + ((196, .50),)
        plan = plan_for(timeline(weak, stems=stems), BEATS)
        resolution = plan.fixed[0][-1]
        self.assertLess(resolution.cue.strength, .70)
        self.assertEqual(resolution.group, '3+3+2')
        self.assertGreater(resolution.target, .90)
        self.assertFalse(plan_for(timeline(RHYTHM[:3])).groups)
        self.assertFalse(plan_for(timeline(weak)).groups)
        self.assertFalse(plan_for(timeline(RHYTHM[:3] + ((202, .95),))).groups)

    def test_pulse_requires_real_accents_and_groups_do_not_share_a_peak(self):
        pulse = plan_for(timeline(PULSE))
        self.assertEqual(pulse.groups, [('pulse', (1., 1.48, 1.96))])
        self.assertFalse(plan_for(timeline(((100, .9), (148, .4), (196, .9)))).groups)
        overlapping = plan_for(timeline(RHYTHM + ((148, .89),)))
        self.assertEqual(overlapping.groups, [('3+3+2', (1., 1.36, 1.72, 1.96))])

    def test_stem_and_timbre_evidence_is_combined_on_the_audio_clock(self):
        spectra = np.zeros((4, 400, 81), dtype=np.float32)
        spectra[:2, 100:105] = 1.
        spectra[3, 210:275] = 1.
        stems = stem_envelopes(spectra)
        features = np.zeros((100, 4), dtype=np.float32)
        features[25:] = 1.
        track = timeline(((100, .92),), stems=stems, mert=mert_changes(features, 25))
        self.assertTrue({'ensemble_hit', 'low_drum', 'bass_attack', 'timbre_change'}
                        .issubset(track.cue(1.).tags))
        self.assertIn('vocal_sustain', track.cue(2.25).tags)
        self.assertGreater(track.cue(2.25).sustain, .8)
        with self.assertRaises(ValueError):
            timeline(stems=stems[:-40])
        spectra[2, 200, 1] = np.nan
        with self.assertRaises(ValueError):
            stem_envelopes(spectra)

    def test_silence_overrides_false_peaks_even_in_a_chorus(self):
        sound = timeline(energy=.001, stems=np.ones((400, 10), dtype=np.float32))
        plan = plan_for(sound, BEATS)
        self.assertEqual(sound.report()['rests'], [[0., 4.]])
        self.assertFalse(sound.landmarks)
        self.assertTrue(all(g.target == 0. and g.cue.tags == ('quiet',) for g in plan.fixed[0]))
        self.assertEqual(plan.report([phrase()])['strong'], 0)
        self.assertFalse(plan.reserve(0, [phrase()], [0]))
        self.assertEqual(len(variants(plan, phrase())), 1)
        self.assertEqual(plan.cost(0, phrase()), 0.)
        self.assertGreater(plan.cost(0, phrase('1b 8 2 7')), 0.)


class ArrangementTests(unittest.TestCase):
    def test_rapid_boundary_between_locked_segments_does_not_acquire_breaks(self):
        sound = timeline(RHYTHM + ((92, .89),))
        segments = [dict(start_seconds=.52, end_seconds=1., bpm=125,
                         source_events=[dict(start='23/25')]),
                    dict(start_seconds=1., end_seconds=2.92, bpm=125, when_beats=BEATS)]
        plan = MusicPlan(sound, segments, [], 13.5)
        for goal in (plan.fixed[0][-1], plan.fixed[1][0]):
            self.assertTrue(goal.rapid)
            self.assertLess(goal.target, .60)
        self.assertFalse(plan.fixed[1][1].rapid)
        self.assertEqual(plan.fixed[1][0].group, '3+3+2')
        composer = SimpleNamespace(tempo_guard=TempoGuard(segments, 13.5), risk_weight=0.)
        choices = [(1., phrase())]
        self.assertEqual(plan.alternatives(1, choices, composer, set()), choices)

    def test_variant_keeps_exact_clock_layout_and_non_target_gestures(self):
        beats = ('0', '3/8', '3/4', '9/8', '3/2', '2')
        row = phrase('1 E8 3 6-2[8:1] 4 7', beats)
        original = deepcopy(row)
        plan = plan_for(timeline(), beats)
        choices = variants(plan, row)
        self.assertEqual(len(choices), 2)
        self.assertEqual(choices[0], (1., original))
        self.assertEqual(row, original)
        variant = choices[1][1]
        self.assertEqual(variant['source_id'], original['id'])
        self.assertEqual(variant['music_accent']['indices'], [0, 2, 4, 5])
        self.assertEqual(variant['where_geometry'], geometry_key(original['events']))
        self.assertEqual([e['beat'] for e in variant['events']], list(beats))
        self.assertEqual([e['objects'] for e in variant['events']],
                         [['1b'], ['E8'], ['3b'], ['6-2[8:1]'], ['4b'], ['7b']])
        self.assertEqual(variant['stats']['objects'], 6)
        self.assertTrue(np.isfinite(variant['y']).all())
        self.assertEqual(len(variants(plan, row, banned=[variant['id']])), 1)
        self.assertEqual(len(variants(plan, variant)), 1)

    def test_regular_pulse_only_accents_strongest_instant_and_preserves_each(self):
        beats = ('0', '1', '2')
        plan = plan_for(timeline(PULSE))
        row = phrase('1 2/7 8', beats)
        choices = variants(plan, row)
        self.assertEqual(len(choices), 2)
        variant = choices[1][1]
        self.assertEqual(variant['music_accent']['indices'], [1])
        self.assertEqual([e['objects'] for e in variant['events']], [['1'], ['2b', '7b'], ['8']])
        self.assertEqual(variant['stats']['each'], 1)

    def test_guard_and_version_veto_and_non_tap_targets_remain_intact(self):
        plan = plan_for(timeline(), BEATS)
        reject = SimpleNamespace(fits=lambda *args: False)
        self.assertEqual(len(variants(plan, phrase(), guard=reject)), 1)
        for token in ['C', 'A2', '2-6[8:1]', '2h[4:1]', '2x', '2b', '2/6']:
            with self.subTest(token=token):
                self.assertEqual(len(variants(plan, phrase('1 8 ' + token + ' 7'))), 1)
        beats = ('0', '3/8', '3/4', '3/2', '2')
        row = phrase('1 E2 8 2 7', beats)
        self.assertEqual(len(variants(plan_for(timeline(), beats), row, version=0)), 1)

    def test_response_cost_reserve_and_report_follow_actual_accent_coverage(self):
        plan = plan_for(timeline(), BEATS)
        plain = phrase()
        response = phrase('1b 8b 2b 7b', identity='expressive')
        self.assertLess(plan.cost(0, response), plan.cost(0, plain))
        self.assertEqual(plan.reserve(0, [plain, response], [0, 1])[0], 1)
        report = plan.report([phrase('1b 8 2b 7')])
        self.assertEqual((report['strong'], report['answered'], report['missed']), (4, 2, 2))
        self.assertEqual([d['answered'] for d in report['details']], [True, False, True, False])
        json.dumps(report, allow_nan=False)

    def test_audio_skips_are_counted_but_fit_is_limited_to_its_source_clock(self):
        missing = phrase('1b 2b 7b', ('0', '3/2', '2'))
        audio = plan_for(timeline())
        self.assertGreater(audio.cost(0, missing), audio.cost(0, phrase('1b 8b 2b 7b')))
        report = audio.report([missing])
        self.assertEqual((report['skipped'], report['missed']), (1, 1))
        self.assertEqual([d['seconds'] for d in report['details'] if not d['answered']], [1.36])
        empty = audio.report([None])
        self.assertEqual((empty['strong'], empty['skipped'], empty['missed']), (4, 4, 4))
        self.assertEqual([d['seconds'] for d in empty['details']], [1., 1.36, 1.72, 1.96])
        segments = [dict(start_seconds=1., end_seconds=2.92, bpm=125,
                         source_events=[dict(start=t) for t in ('1', '43/25', '49/25')])]
        fit = MusicPlan(timeline(), segments, [], 13.5)
        fit_report = fit.report([missing])
        self.assertEqual((fit_report['strong'], fit_report['missed']), (3, 0))
        self.assertEqual(fit.cost(0, missing), 0.)


if __name__ == '__main__':
    unittest.main()
