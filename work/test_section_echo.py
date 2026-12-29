"""Synthetic Audio-only checks of optional prefix-bound bar answers."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from hand_flow import HandFlow
from mct_v4_core import metrics
from section_echo import echo_choices, planned_echoes
from tempo_playability import TempoGuard
from when_what_where import geometry_key


def row(keys, name='donor', beats=tuple(range(8))):
    events = [dict(beat=str(beat), bpm=125, objects=chord.split('/'))
              for beat, chord in zip(beats, keys.split(), strict=True)]
    stats = metrics(events, 8)
    return dict(id=name, source_id='origin-'+name, motif='original', beats=8, events=events,
                stats=stats, y=np.asarray(stats['vector'], dtype=np.float32))


class EchoTests(unittest.TestCase):
    def setUp(self):
        self.segments = [dict(start_seconds=4.*i, end_seconds=4.*(i+1), bpm=120)
                         for i in range(3)]
        self.composer = SimpleNamespace(
            planning_mode='accent-first', tempo_guard=TempoGuard(self.segments, 13.5),
            hand_flow=HandFlow(performance=True), strain_limits=np.array([16., 24.]),
            risk_weight=0., ys=np.ones(16), game_version=None)
        self.source = row('1 2 3 4 3 2 4 5', 'source')
        self.donor = row('1 4 2 3 4 6 3 7')

    def propose(self, *, source=None, donor=None, seam=False, banned=(), index=1):
        a, b = source or self.source, donor or self.donor
        beam = [(0., [a]+[None]*(index-1), {}, {})]
        return echo_choices(index, 0, beam, [(2., b)], self.composer, b['y'], banned, seam=seam)

    def test_planned_echo_falls_back_on_clock_mismatch(self):
        prior = row('1 2 3 4 3 2 4 5', 'prior', beats=(0, 1, 2, 3, 4, 5, '25/4', 7))
        beam = [(0., [self.source, prior], {}, {})]
        answer = dict(reference=1, seam=True, similarity=.93)
        args = (beam, [(2., self.donor)], self.composer, self.donor['y'], ())
        self.assertFalse(planned_echoes(2, answer, *args))
        answer['alternatives'] = [dict(reference=0, seam=False, similarity=.87)]
        options = planned_echoes(2, answer, *args)
        self.assertTrue(options)
        for _, variant in options:
            info = variant['section_echo']
            self.assertEqual((info['segment'], info['source'], info['seam']), (0, 'source', False))

    def test_planned_echo_stops_at_first_success_or_two_attempts(self):
        alternate = dict(reference=0, seam=False, similarity=.87)
        answer = dict(reference=1, seam=True, similarity=.93, alternatives=[alternate, alternate])
        args = (2, answer, [], [], self.composer, self.donor['y'], {'excluded'})
        result = [(1., self.donor)]
        with patch('section_echo.echo_choices', return_value=result) as propose:
            self.assertIs(planned_echoes(*args), result)
            propose.assert_called_once_with(2, 1, *args[2:], seam=True)
        with patch('section_echo.echo_choices', return_value=[]) as propose:
            self.assertEqual(planned_echoes(*args), [])
            self.assertEqual(propose.call_count, 2)
            propose.assert_called_with(2, 0, *args[2:], seam=False)

    def test_both_reference_bars_mirror_first_without_mutating_either_row(self):
        before = deepcopy((self.source['events'], self.donor['events']))
        for seam, keys in ((False, '8765'), (True, '6754')):
            options = self.propose(seam=seam)
            self.assertEqual([v['section_echo']['placement'] for _, v in options],
                             ['left_right', 'rotation_180'])
            self.assertLess(options[0][0], options[1][0])
            variant = options[0][1]
            info = variant['section_echo']
            self.assertEqual((info['segment'], info['source'], info['seam']), (0, 'source', seam))
            self.assertEqual((info['attacks'], info['matched']), (4, 4))
            self.assertEqual([e['objects'] for e in variant['events'][:4]], [[key] for key in keys])
            self.assertEqual(variant['events'][4:], self.donor['events'][4:])
            self.assertEqual([e['beat'] for e in variant['events']], list(map(str, range(8))))
            self.assertEqual(variant['source_id'], self.donor['source_id'])
            self.assertNotEqual(variant['motif'], self.donor['motif'])
            self.assertEqual(variant['where_geometry'], geometry_key(variant['events']))
            self.assertEqual(variant['stats'], metrics(variant['events'], 8))
            np.testing.assert_allclose(variant['y'], variant['stats']['vector'])
            self.assertTrue(self.composer.tempo_guard.fits(1, variant, 120))
        self.assertEqual(before, (self.source['events'], self.donor['events']))

    def test_destination_owns_each_modifiers_hold_duration_and_bpm(self):
        source = row('1 2b/7 3h[16:1] 4 3 2 4 5', 'source')
        donor = row('1 4/8b 2xh[8:1] 3 4 6 3 7')
        source['events'][2]['bpm'] = 180
        options = self.propose(source=source, donor=donor)
        self.assertTrue(options)
        variant = options[0][1]
        self.assertEqual(variant['events'][1]['objects'], ['2', '7b'])
        self.assertEqual(variant['events'][2]['objects'], ['6xh[8:1]'])
        self.assertEqual(variant['events'][2]['bpm'], 125)
        for name in ('each', 'objects', 'attacks', 'holds', 'slides', 'touches'):
            self.assertEqual(variant['stats'][name], donor['stats'][name])
        np.testing.assert_allclose(variant['y'][:9], donor['y'][:9])

    def test_no_crossing_hold_slide_or_retiming(self):
        for token in ('4h[4:2]', '4-8[8:1]', '4-8b[8:1]', 'Ch[4:2]'):
            with self.subTest(token=token):
                donor = row('1 4 2 '+token+' 4 6 3 7')
                self.assertFalse(self.propose(donor=donor))
                source = row('1 2 3 '+token+' 3 2 4 5', 'source')
                self.assertFalse(self.propose(source=source))
                self.assertFalse(self.propose(source=source, seam=True))
                source = row('1 2 3 4 3 2 4 '+token, 'source')
                self.assertFalse(self.propose(source=source, seam=True))
        shifted = row('1 4 2 3 4 6 3 7', beats=(0, 1, '9/4', 3, 4, 5, 6, 7))
        self.assertFalse(self.propose(donor=shifted))

    def test_complete_tracks_touches_and_chord_counts_are_not_overwritten(self):
        # Isolate token construction from the independent hand veto below.
        with patch.object(self.composer.hand_flow, 'selection_cost', return_value=.1):
            for token in ('1-5b[8:1]', 'E2', '1b/6'):
                donor = row(token+' 4 2 3 4 6 3 7', token)
                options = self.propose(donor=donor)
                self.assertTrue(options)
                for _, new in options:
                    self.assertEqual(new['events'][0], donor['events'][0])
                    self.assertEqual(new['section_echo']['matched'], 3)
                    self.assertEqual(new['stats']['objects'], donor['stats']['objects'])

    def test_reject_unsupported_modes_incomplete_prefix_and_full_tiling(self):
        self.composer.planning_mode = 'joint'
        self.assertTrue(self.propose(index=2))
        self.assertFalse(self.propose(index=2, seam=True))
        for key in ('source_events', 'when_beats'):
            self.segments[1][key] = ()
            self.assertFalse(self.propose())
            del self.segments[1][key]
        self.assertFalse(self.propose(donor=row('1 4 2 3 6 7 5 4')))
        for field in ('accent_motion', 'abac_style', 'section_echo', 'bar_return', 'tap_route'):
            self.assertFalse(self.propose(donor=dict(self.donor, **{field: True})))
        self.assertFalse(self.propose(source=dict(self.source, section_echo=dict(segment=0))))
        self.composer.planning_mode = 'locked-when'
        self.assertFalse(self.propose())

    def test_bounded_distinct_choices_banned_ids_stable_on_retries(self):
        baseline = self.propose()
        ids = [v['id'] for _, v in baseline]
        self.assertEqual(ids, [v['id'] for _, v in self.propose()])
        self.assertFalse(self.propose(banned=set(ids)))
        self.assertTrue(set(ids).isdisjoint(v['id'] for _, v in self.propose(index=2)))
        choices = [(2., row('1 4 2 3 4 6 3 '+str(i), str(i))) for i in range(1, 9)]
        beam = [(0., [self.source], {}, {})]
        options = echo_choices(1, 0, beam, choices, self.composer, self.donor['y'], ())
        self.assertLessEqual(len(options), 6)
        self.assertEqual(len(options), len({r['id'] for _, r in options}))
        self.assertEqual(len(choices), 8)

    def test_guards_and_batched_risk_and_local_music_delta(self):
        base = self.propose()
        self.composer.music_plan = SimpleNamespace(cost=lambda i,r: 1. if r.get('section_echo') else 0.)
        with patch('section_echo._risk_delta', return_value=np.full(len(base), .12)) as batch:
            options = self.propose()
            batch.assert_called_once()
            self.assertAlmostEqual(options[0][0]-base[0][0], .35+.12)
        for obj, method, result in ((self.composer.tempo_guard, 'fits', False),
                                    (self.composer.tempo_guard, 'join_cost', None),
                                    (self.composer.hand_flow, 'selection_cost', 1.)):
            with patch.object(obj, method, return_value=result):
                self.assertFalse(self.propose())
        self.composer.game_version = 26
        with patch('phrase_dialogue.phrase_supported', return_value=False):
            self.assertFalse(self.propose())
        self.composer.strain_limits = np.zeros(2)
        self.assertFalse(self.propose())


if __name__ == '__main__':
    unittest.main()
