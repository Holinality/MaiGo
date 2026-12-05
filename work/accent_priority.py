"""Acoustic accent ranking for complete MCT configurations."""
from fractions import Fraction
from functools import lru_cache

import numpy as np

from chart_schema_v3 import parse_object
from mct_v4_core import HOP, SR, object_tail
from rhythm_evidence import quiet_frames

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
        # Separate accents by a small fraction of the current musical beat.
        spacing = max(3, round(self.seconds_per_beat * FRAMES_PER_SECOND / 4))
        budget = max(1, round((end-start) / self.seconds_per_beat))
        peaks = []
        for index in np.argsort(-raw,kind='stable'):
            if self.strength[index]<.66 or len(peaks)>=budget:
                break
            if all(abs(int(index)-i)>=spacing for i in peaks):
                peaks.append(int(index))
        self.peaks = tuple(sorted(i+self.first for i in peaks))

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
        return sum(not any(abs(p-f)<=3 for f in frames) for p in self.peaks)/len(self.peaks)

    def grid_cost(self, events):
        if self.source_clock is not None or not events:
            return 0.
        frames = [round(t*FRAMES_PER_SECOND) for t,_ in self.heads(events)]
        quiet_hits = sum(0 <= f-self.first < len(self.quiet) and self.quiet[f-self.first] for f in frames)
        return 2.5*self.missed(frames) + 1.75*quiet_hits/len(frames)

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
        return 4.*self.missed(audible)+.75*tail_penalty+.65*emphasis_penalty
