"""Audio edge regressions. Synthetic features only, no model or GPU required."""
import unittest
from fractions import Fraction
from types import SimpleNamespace

import numpy as np

from audio_activity import audible_bounds, bind_audio_edges
from audio_when import freeze, select_positions
from mct_v4_core import HOP, SR
from tempo_playability import TempoGuard


def signal(start=310, stop=1034):
    audio = np.zeros((1034, 80), dtype=np.float32)
    audio[:, 77] = np.log1p(.00001 * 100)
    audio[start:stop, 77] = np.log1p(.12 * 100)
    evidence = np.zeros(len(audio))
    evidence[start:start+2] = .8
    return audio, evidence


def phrase(key, beat, token='1', bpm=120, tail=0.):
    return dict(id=key, bpm=bpm, stats=dict(tail_beats=tail),
                events=[dict(beat=beat, bpm=bpm, objects=[token])])


def sections():
    return [dict(start_seconds=4.*i, end_seconds=4.*(i+1), bpm=120, begin_beat=i*8)
            for i in range(3)]


def bind(audio, evidence, segments, *rows, locked=False, stop=12.):
    composer = SimpleNamespace(level=13.5, rows=rows, strain_limits=np.asarray([20., 20.]))
    return bind_audio_edges(audio, evidence, segments, 120, stop, composer, locked=locked)


class AudioActivityTests(unittest.TestCase):
    def test_energy_and_transient_agree_after_codec_noise_and_an_isolated_spike(self):
        audio, evidence = signal(stop=850)
        evidence[:20] = 1.
        audio[70, 77] = 1.
        audio[980, 77] = 1.
        evidence[310] = 0.
        first, last = audible_bounds(audio, evidence, 12.)
        self.assertAlmostEqual(first, 311*HOP/SR)
        self.assertAlmostEqual(last, 850*HOP/SR)
        self.assertAlmostEqual(audible_bounds(audio, evidence, 9.)[1], 9.)

    def test_immediate_music_and_quiet_fade_without_an_onset(self):
        audio, evidence = signal(start=0)
        self.assertEqual(audible_bounds(audio, evidence, 12.)[0], 0.)
        audio, evidence = signal()
        evidence[:] = 0.
        audio[100:310, 77] = np.log1p(.002 * 100)
        self.assertAlmostEqual(audible_bounds(audio, evidence, 12.)[0], 101*HOP/SR)

    def test_silent_audio_is_not_an_entire_chart_of_forced_notes(self):
        audio, evidence = signal(start=0, stop=0)
        with self.assertRaisesRegex(ValueError, '音乐信号'):
            audible_bounds(audio, evidence, 12.)

    def test_entry_constraints_are_local_even_with_a_warm_tempo_cache(self):
        audio, evidence = signal()
        segments = sections()
        early, late = phrase('a', '7'), phrase('b', '15/2')
        info = bind(audio, evidence, segments, early, late)
        self.assertFalse(info['audio_edge_rests'])
        guard = TempoGuard(segments, 13.5)
        self.assertTrue(guard.fits(1, early, 120))
        self.assertFalse(guard.fits(0, early, 120))
        self.assertTrue(guard.fits(0, late, 120))
        self.assertEqual(segments[0]['start_seconds'], 0.)
        self.assertEqual(late['events'][0]['beat'], '15/2')

    def test_empty_partial_phrase_rests_and_preserves_next_original_downbeat(self):
        audio, evidence = signal(start=660)
        segments = sections()
        info = bind(audio, evidence, segments, phrase(1, '0'), phrase(2, '31/4', bpm=290))
        self.assertEqual(info['audio_edge_rests'], [1])
        self.assertTrue(segments[0]['silence'])
        self.assertTrue(segments[1]['silence'])
        self.assertFalse(segments[2].get('silence'))
        self.assertEqual(segments[2]['start_seconds'], 8.)

    def test_tail_occupation_including_carries_and_locked_candidates(self):
        audio, evidence = signal(start=0)
        segments = sections()
        carry = phrase('hold', '15/2', '1h[4:1]', tail=.5)
        tap = phrase('tap', '0')
        bind(audio, evidence, segments, tap, carry, stop=8.125)
        guard = TempoGuard(segments, 13.5)
        self.assertTrue(guard.fits(0, carry, 120))
        self.assertFalse(guard.fits(1, carry, 120))
        self.assertFalse(guard.fits(2, carry, 120))
        self.assertTrue(guard.fits(2, tap, 120))
        segments[2]['when_beats'] = ('0',)
        guard = TempoGuard(segments, 13.5)
        self.assertFalse(guard.fits(2, carry, 120))
        self.assertTrue(guard.fits(2, tap, 120))

    def test_negative_audio_offset_and_loud_false_early_evidence(self):
        onset = np.zeros(500)
        onset[:220] = 1.
        beats = select_positions(onset, -.25, .5, 8., 2, not_before=2.54)
        self.assertEqual(len(beats), 2)
        self.assertGreaterEqual(-.25 + float(beats[0])*.5, 2.54)

    def test_locked_when_counts_use_only_the_audible_remainder(self):
        audio, evidence = signal()
        evidence[:250] = 1.
        for counts in ([1, 8], [8]):
            segments = sections()
            info = bind(audio, evidence, segments, locked=True)
            plan = freeze(audio, segments, dict(phrases=[dict(role='body', attacks=8)]*3),
                          counts, 0., 120, [], evidence=evidence)
            times = [float(Fraction(t)) for t in plan['event_times']]
            self.assertGreaterEqual(min(times), info['first_active_seconds'])
            self.assertEqual(len(segments[0]['when_beats']), int(1 in counts))
            self.assertEqual(len(segments[1]['when_beats']), 8)
            if 1 not in counts:
                self.assertEqual(plan['phrases'][0]['role'], 'silence')


if __name__ == '__main__':
    unittest.main()
