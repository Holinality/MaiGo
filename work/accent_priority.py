"""Acoustic accent ranking for complete MCT configurations."""
from fractions import Fraction
from functools import lru_cache

import numpy as np

from chart_schema_v3 import parse_object
from mct_v4_core import HOP, SR, object_tail
from rhythm_evidence import grid_evidence, onset_peaks, quiet_frames

DEFAULT_MODE = 'fit'
DEFAULT_PLANNING_MODE = 'accent-first'
FRAMES_PER_SECOND = SR / HOP


@lru_cache(maxsize=65536)
def _articulation(token, bpm):
    obj = parse_object(token, bpm)
    # A zero-duration Hold has no independent audio release.
    hold = float(object_tail(obj, bpm)) if obj['kind'] in ('hold', 'touch_hold') else 0.
    star = obj['kind'] == 'slide'
    # Distinct branch endings, each with only one initial wait. A shared
    # landing (including WiFi) is one musical cue.
    tails = tuple(sorted({float(object_tail(dict(obj, branches=[branch]), bpm))
                          for branch in obj.get('branches', ())}))
    return hold, star or 'b' in obj['text'].split('[',1)[0], tails


def note_role(token, bpm):
    return _articulation(token, bpm)[:2]


class AccentProfile:
    """Keep one acoustic target per close group of onset peaks."""

    def __init__(self, audio, start, end, bpm, source_clock=None, *, evidence=None):
        self.start = float(start)
        self.seconds_per_beat = 60 / bpm
        self.source_clock = source_clock
        self.first = max(0, round(start * FRAMES_PER_SECOND))
        stop = min(len(audio), round(end * FRAMES_PER_SECOND))
        self.last = stop
        self.strength = np.asarray([], dtype=np.float32)
        self.peaks = ()
        self.quiet = np.zeros(0, dtype=bool)
        self.grid_cache = {}
        self._accent_cache = {}
        self._release_cache = {}
        self._energy = audio[:, 77]
        self._onsets = evidence
        self._raw = audio[:, 76]
        self.match_radius = max(1, round(min(.032, self.seconds_per_beat / 12) * FRAMES_PER_SECOND))
        if stop <= self.first:
            return
        raw = (evidence[self.first:stop] if evidence is not None
               else np.expm1(np.maximum(audio[self.first:stop,76],0)))
        if evidence is not None and source_clock is None:
            self.quiet = quiet_frames(audio[self.first:stop], raw, FRAMES_PER_SECOND)
        floor, high = np.quantile(raw, [.2,.9])
        if high-floor <= 1e-5:
            high = float(raw.max())
        if high-floor <= 1e-5:
            return
        self.strength = np.clip((raw-floor)/(high-floor), 0, 1)
        # Keep the 90th percentile for timing tolerance, but distinguish
        # cymbal/kick accents from the quieter pulses in a continuous fill.
        self._floor, self._high, self._peak = float(floor), float(high), float(raw.max())
        # A quick fill can contain several distinct attacks within a beat.
        # Pick local peaks by salience instead of suppressing the entire fill.
        budget = max(1, round(2.5 * (end-start) / self.seconds_per_beat))
        peaks = onset_peaks(self.strength, FRAMES_PER_SECOND)
        peaks = sorted(peaks, key=lambda index: raw[index], reverse=True)[:budget]
        self.peaks = tuple(sorted(int(i)+self.first for i in peaks))

    def strength_at(self, frame):
        if frame in self._accent_cache:
            return self._accent_cache[frame]
        if not self.peaks or not 0 <= frame < len(self._raw):
            return 0.
        # Tails can be in a later phrase. Read its actual audio on the
        # shared clock without adding another WHEN or modifying its notes.
        window = slice(max(0, frame-2), frame+3)
        raw = (float(self._onsets[window].max()) if self._onsets is not None
               else float(np.expm1(max(0., float(self._raw[window].max())))))
        delta = max(0., raw-self._floor)
        value = (.6 * min(1., delta/(self._high-self._floor))
                 + .4 * min(1., delta/(self._peak-self._floor)))
        self._accent_cache[frame] = value
        return value

    def release_support(self, frame):
        """A note can resolve at an onset or at the end of a sustained sound."""
        if frame not in self._release_cache:
            value = self.strength_at(frame)
            width = round(.06 * FRAMES_PER_SECOND)
            if width <= frame <= len(self._energy)-width:
                before = float(self._energy[frame-width:frame].mean())
                after = float(self._energy[frame:frame+width].mean())
                # log1p(RMS * 100) difference, with a floor for quiet noise.
                value = max(value, min(1., (before-after-.15)/.70))
            self._release_cache[frame] = value
        return self._release_cache[frame]

    def heads(self, events):
        if self.source_clock is not None:
            return self.source_clock
        return tuple((self.start+float(Fraction(e['beat']))*self.seconds_per_beat,
                      60/self.seconds_per_beat) for e in events)

    def missed(self, frames):
        if not self.peaks:
            return 0.
        frames = iter(sorted(set(frames)))
        frame = next(frames, None)
        missed = 0.
        total = 0.
        for peak in self.peaks:
            strength = float(self.strength[peak - self.first])
            total += strength
            while frame is not None and frame < peak - self.match_radius:
                frame = next(frames, None)
            if frame is not None and frame <= peak + self.match_radius:
                frame = next(frames, None)
            else:
                missed += strength
        return missed / total if total else 0.

    def grid_cost(self, events):
        if self.source_clock is not None or not events:
            return 0.
        frames = []
        unsupported = 0.
        for event in events:
            beat = event['beat']
            if beat not in self.grid_cache:
                t = self.start + float(Fraction(beat)) * self.seconds_per_beat
                frame = round(t * FRAMES_PER_SECOND)
                local = frame - self.first
                quiet = 0 <= local < len(self.quiet) and self.quiet[local]
                support = grid_evidence(self.strength, t - self.first / FRAMES_PER_SECOND,
                                        FRAMES_PER_SECOND, self.seconds_per_beat / 6)
                self.grid_cache[beat] = frame, 1.75 if quiet else 1.5 * max(0., .35 - support)
            frame, penalty = self.grid_cache[beat]
            frames.append(frame)
            unsupported += penalty
        return 3. * self.missed(frames) + unsupported / len(frames)

    def configuration_cost(self, events):
        if self.last <= self.first:
            return 0.
        clock = self.heads(events)
        if len(clock)!=len(events):
            raise ValueError('音频重音候选与锁定采音数不一致')
        audible = []
        releases = []
        landings = []
        emphasis = []
        for event,(seconds, target_bpm) in zip(events,clock):
            head = round(seconds*FRAMES_PER_SECOND)
            audible.append(head)
            emphasized = len(event['objects'])>1
            for token in event['objects']:
                hold, marked, tails = _articulation(token,event['bpm'])
                emphasized |= marked
                if hold > 0:
                    tail = round((seconds+hold*60/target_bpm)*FRAMES_PER_SECOND)
                    if self.first<=tail<self.last:
                        audible.append(tail)
                    if 0 <= tail < len(self._energy):
                        releases.append(self.release_support(tail))
                for beats in tails:
                    tail = round((seconds+beats*60/target_bpm)*FRAMES_PER_SECOND)
                    if 0 <= tail < len(self._energy):
                        landings.append(self.release_support(tail))
            if emphasized and self.peaks:
                emphasis.append(1.-self.strength_at(head))
        if not self.peaks:
            # A legato phrase may have no attack peaks at all. A measured
            # decay still supports a release, while flat audio stays neutral.
            return -.20 * max(landings + releases, default=0.)
        tail_penalty = 1.-sum(releases)/len(releases) if releases else 0.
        emphasis_penalty = sum(emphasis)/len(emphasis) if emphasis else 0.
        # Slide landings are gestures, not additional attacks. Keep their
        # effect below a single strong head accent and independent of count.
        landing_cost = .30 * (.5 - sum(landings)/len(landings)) if landings else 0.
        return 2.5*self.missed(audible)+.75*tail_penalty+.65*emphasis_penalty+landing_cost
