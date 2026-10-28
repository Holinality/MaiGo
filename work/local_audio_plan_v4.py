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
