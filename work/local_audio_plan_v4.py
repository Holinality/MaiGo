"""Time-aligned local inference windows over full-song bar memory."""
from bisect import bisect_right
from fractions import Fraction
import math


def chart_bar_intervals(cells):
    end = Fraction(cells[-1]['end_beat'])
    starts = [Fraction(c['beat']) for c in cells]
    def seconds(beat):
        if beat >= end:
            return float(Fraction(cells[-1]['end']))
        cell = cells[max(0, bisect_right(starts, beat) - 1)]
        return float(Fraction(cell['start']) + (beat - Fraction(cell['beat'])) *
                     60 / Fraction(str(cell['bpm'])))
    return [(seconds(Fraction(i*4)), seconds(min(end, Fraction((i+1)*4))))
            for i in range(max(1, math.ceil(end / 4)))]


def local_plan_windows(intervals, duration, seconds=12.):
    if not math.isfinite(duration) or duration <= 0 or seconds <= 0:
        raise ValueError('音频时长或规划窗口无效')
    grouped = {}
    for index, (begin, end) in enumerate(intervals):
        midpoint = min(duration - 1e-6, max(0., (begin + end) / 2))
        bucket = int(midpoint // seconds)
        grouped.setdefault(bucket, []).append(index)
    return [(bucket * seconds, min(duration, (bucket + 1) * seconds), indices)
            for bucket, indices in sorted(grouped.items())]


def window_contributions(intervals, windows, sections, margin=2.):
    """Mix two predictions of the same bar only inside shared audio.

    The model already returns every bar for each padded local context. The
    original owner has at least half the weight. Do not borrow across a
    section cut, a skipped window, or an unobserved bar midpoint.
    """
    cuts = sorted(float(s['start_seconds']) for s in (sections or ()) if 'start_seconds' in s)
    groups = [[] for _ in windows]
    for owner, (start, end, indices) in enumerate(windows):
        for index in indices:
            a, b = intervals[index]
            mid = (a+b)/2
            other = owner-1 if mid-start < end-mid else owner+1
            edge = start if other < owner else end
            distance = abs(mid-edge)
            share = 0.
            if 0 <= other < len(windows) and distance < margin and start <= mid <= end:
                adjacent_start, adjacent_end, _ = windows[other]
                if (adjacent_end if other < owner else adjacent_start) != edge:
                    groups[owner].append((index,1.))
                    continue
                # Keep a real phrase entrance sharp. A cut between the bar
                # midpoint and the other window also ends the overlap.
                before = bisect_right(cuts, min(mid,edge)-.25)
                if before == len(cuts) or cuts[before] > max(mid,edge)+.25:
                    share = .5 * (1. - distance/margin)
                    groups[other].append((index,share))
            groups[owner].append((index,1.-share))
    return [sorted(group) for group in groups]
