"""Synthetic, CPU-only tests of pre-selection motion proposals."""
from copy import deepcopy
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import numpy as np

from accent_motion import motion_choices
from hand_flow import HandFlow
from mct_v4_core import metrics
from music_arrangement import MusicPlan
from tempo_playability import TempoGuard
from test_music_arrangement import BEATS, PULSE, RHYTHM, phrase, timeline
from when_what_where import geometry_key


FIVE = ('0', '1/2', '1', '3/2', '2')
PULSES = PULSE + ((124, .42), (172, .42))
RESPONSE = ((100, .86), (124, .42), (148, .98))


def fixture(notes='1 2/7 8 3 6', beats=FIVE, attacks=PULSES, *, mode='locked', guidance=()):
    segment = dict(start_seconds=1., end_seconds=2.92, bpm=125)
    if mode == 'locked':
        segment['when_beats'] = beats
    elif mode == 'fit':
        segment['source_events'] = [dict(start=str(t), bpm=125) for t in (1., 1.24, 1.48, 1.72, 1.96)]
    plan = MusicPlan(timeline(attacks), [segment], [], 13.5, guidance=guidance)
    composer = SimpleNamespace(music_plan=plan, tempo_guard=TempoGuard([segment], 13.5),
                               strain_limits=np.array([16., 24.]), ys=np.ones(16),
                               hand_flow=HandFlow(performance=True), game_version=None, risk_weight=0.)
    row = phrase(notes, beats)
    stats = metrics(row['events'], row['beats'])
    row.update(stats=stats, y=np.asarray(stats['vector']), source_id='original', motif='old')
    return composer, row


def proposals(composer, row, *, each=None, banned=()):
    target = row['y'].copy()
    if each is not None:
        target[5] = each
    choices = [(3., row)]
    ranked = motion_choices(0, choices, composer, banned, target)
    assert ranked[0][1] is row
    return ranked[1:]


class MotionTests(unittest.TestCase):
    def test_moves_weak_each_without_changing_attacks_or_source(self):
        for mode in ('audio', 'fit', 'locked'):
            # Fit's native donor beats intentionally differ from the source.
            beats = ('0', '1/4', '1/2', '3/4', '1') if mode == 'fit' else FIVE
            composer, row = fixture(beats=beats, mode=mode)
            original = deepcopy(row['events'])
            options = proposals(composer, row)
            self.assertTrue(options, mode)
            for score, new in options:
                info = new['accent_motion']
                json.dumps(info)
                self.assertEqual(info['evidence'], 'pulse')
                self.assertEqual((info['from_each'], info['focus']), (1, 2))
                self.assertAlmostEqual(info['focus_seconds'], 1.48)
                self.assertEqual(new['source_id'], 'original')
                self.assertNotEqual(new['motif'], row['motif'])
                self.assertTrue(new['id'].startswith('motion:0:'))
                self.assertEqual(new['stats'], metrics(new['events'], new['beats']))
                self.assertEqual(new['where_geometry'], geometry_key(new['events']))
                np.testing.assert_allclose(new['y'], new['stats']['vector'])
                self.assertEqual(tuple(e['beat'] for e in new['events']), beats)
                self.assertEqual([len(e['objects']) for e in new['events']], [1, 1, 2, 1, 1])
                self.assertTrue(all(t.isdigit() for e in new['events'] for t in e['objects']))
                self.assertEqual(new['stats']['objects'], row['stats']['objects'])
                plan = composer.music_plan
                gain = plan.cost(0, row) - plan.cost(0, new)
                self.assertGreaterEqual(gain, .10)
                extra = np.mean(np.square(new['y'][:11] - row['y'][:11]))
                self.assertAlmostEqual(score, 3. - .35*gain + extra)
                self.assertTrue(composer.tempo_guard.fits(0, new, 125))
            self.assertEqual(row['events'], original)

    def test_single_each_requires_a_real_group_and_room_in_the_target(self):
        composer, row = fixture('1 2 3 4', BEATS, RHYTHM)
        self.assertFalse(proposals(composer, row, each=.1))
        options = proposals(composer, row, each=.3)
        self.assertTrue(options)
        for _, new in options:
            self.assertEqual(new['accent_motion']['evidence'], '3+3+2')
            self.assertIsNone(new['accent_motion']['from_each'])
            self.assertEqual(new['stats']['each'], 1)
        # An incomplete group is not evidence of a different pattern.
        composer, row = fixture('1 2 3', BEATS[:3], RHYTHM)
        self.assertFalse(proposals(composer, row, each=.5))

    def test_response_can_use_two_transients_but_not_noise_or_rapid_motion(self):
        composer, row = fixture('1 2/7 8', FIVE[:3], RESPONSE)
        options = proposals(composer, row)
        self.assertTrue(options)
        self.assertEqual(options[0][1]['accent_motion']['evidence'], 'response')
        for attacks, beats in (((), FIVE[:3]), (((100, .82), (124, .42), (148, .65)), FIVE[:3]),
                               (((100, .92), (108, .42), (116, .90)), ('0', '1/6', '1/3'))):
            self.assertFalse(proposals(*fixture('1 2/7 8', beats, attacks), each=.6))
        for intent in ('soften', 'sustain'):
            guidance = [dict(intent=intent, start=1.2, end=1.3)]
            self.assertFalse(proposals(*fixture(guidance=guidance)))

    def test_prior_occupancy_blocks_proposal_and_non_taps_remain_intact(self):
        attacks = ((124, .86), (148, .42), (172, .98))
        for previous in ('1h[4:2]', '1-5[4:1]', 'Ch[4:2]'):
            self.assertFalse(proposals(*fixture(previous+' 1 2/7 8 E1', FIVE, attacks)))
        for token in ('C', '1-5[4:1]', '8h[4:1]', '2x', '1b'):
            self.assertFalse(proposals(*fixture('1 2/7 '+token+' 3 6')))
        composer, row = fixture('C 1 2/7 8 3h[4:1]', FIVE, attacks)
        composer.hand_flow = SimpleNamespace(selection_cost=lambda *args: .1)
        options = proposals(composer, row)
        self.assertTrue(options)
        for _, new in options:
            for j in (0, -1):
                self.assertEqual(new['events'][j], row['events'][j])

    def test_guards_risk_gain_and_missing_planner_dependencies(self):
        for attr in ('game_version', 'hand_flow'):
            composer, row = fixture()
            delattr(composer, attr)
            self.assertFalse(proposals(composer, row))
        composer, row = fixture()
        for attr in ('music_accent', 'accent_motion', 'tap_route', 'abac_style', 'bar_return'):
            self.assertFalse(proposals(composer, dict(row, **{attr: True})))
        for obj, method, result in ((composer.tempo_guard, 'fits', False),
                                    (composer.music_plan, 'cost', .4),
                                    (composer.hand_flow, 'selection_cost', 1.)):
            with patch.object(obj, method, return_value=result):
                self.assertFalse(proposals(composer, row))
        normal = proposals(composer, row)
        with patch('accent_motion._risk_delta', return_value=[.28]*len(normal)) as batch:
            risk = proposals(composer, row)
            batch.assert_called_once()
            self.assertAlmostEqual(risk[0][0], normal[0][0]+.28)
        composer.strain_limits = np.zeros(2)
        self.assertFalse(proposals(composer, row))

    def test_same_clock_deduplicates_donors_and_bans_survive_retries(self):
        composer, row = fixture(mode='fit')
        other = dict(row, id='other', source_id='other',
                     events=phrase('7 3/6 2 8 1', ('0','1','2','3','4'))['events'])
        choices = [(1., row), (2., other)]
        variants = motion_choices(0, choices, composer, (), row['y'])[2:]
        ids = [v['id'] for _, v in variants]
        self.assertTrue(ids)
        self.assertLessEqual(len(ids), 4)
        self.assertEqual(ids, [v['id'] for _, v in proposals(composer, row)])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(proposals(composer, row, banned=ids))


if __name__ == '__main__':
    unittest.main()
