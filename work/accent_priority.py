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
def note_role(token, bpm):
    obj = parse_object(token, bpm)
    # A zero-duration Hold has no independent audio release.
    hold = float(object_tail(obj, bpm)) if obj['kind'] in ('hold', 'touch_hold') else 0.
    star = obj['kind'] == 'slide'
    return hold, star or 'b' in obj['text'].split('[',1)[0]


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
        # A quick fill can contain several distinct attacks within a beat.
        # Pick local peaks by salience instead of suppressing the entire fill.
        budget = max(1, round(2.5 * (end-start) / self.seconds_per_beat))
        peaks = onset_peaks(self.strength, FRAMES_PER_SECOND)
        peaks = sorted(peaks, key=lambda index: self.strength[index], reverse=True)[:budget]
        self.peaks = tuple(sorted(int(i)+self.first for i in peaks))

    def strength_at(self, frame):
        left = max(0,frame-self.first-2)
        right = min(len(self.strength),frame-self.first+3)
        return float(self.strength[left:right].max()) if left<right else 0.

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
        if not self.peaks:
            return 0.
        clock = self.heads(events)
        if len(clock)!=len(events):
            raise ValueError('音频重音候选与锁定采音数不一致')
        audible = []
        releases = []
        emphasis = []
        for event,(seconds, target_bpm) in zip(events,clock):
            head = round(seconds*FRAMES_PER_SECOND)
            audible.append(head)
            emphasized = len(event['objects'])>1
            for token in event['objects']:
                hold, marked = note_role(token,event['bpm'])
                emphasized |= marked
                if hold > 0:
                    tail = round((seconds+hold*60/target_bpm)*FRAMES_PER_SECOND)
                    if self.first<=tail<self.last:
                        audible.append(tail)
                        releases.append(1.-self.strength_at(tail))
            if emphasized:
                emphasis.append(1.-self.strength_at(head))
        tail_penalty = sum(releases)/len(releases) if releases else 0.
        emphasis_penalty = sum(emphasis)/len(emphasis) if emphasis else 0.
        return 2.5*self.missed(audible)+.75*tail_penalty+.65*emphasis_penalty
