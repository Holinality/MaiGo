"""Offline comparison of exported DX motion on two fixed historical grids.

Run python -B work/window_review.py EXPORT_DIR. Only the rendered chart and
its audio annotations are measured. No planner windows or model are loaded.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
from statistics import mean, median

from chart_schema_v3 import parse_chart


class _Clock:
    """Piecewise-linear beat/second map from rendered Simai controls."""

    def __init__(self, cells):
        self.beats = [float(Fraction(c['beat'])) for c in cells]
        self.seconds = [float(Fraction(c['start'])) for c in cells]
        self.beats.append(float(Fraction(cells[-1]['end_beat'])))
        self.seconds.append(float(Fraction(cells[-1]['end'])))
        self.hits = [(b, c['objects']) for b, c in zip(self.beats, cells) if c['objects']]
        self.attacks = [b for b, _ in self.hits]

    @staticmethod
    def _convert(value, src, dst):
        i = max(0, min(len(src) - 2, bisect_right(src, value) - 1))
        return dst[i] + (dst[i+1] - dst[i]) * (value - src[i]) / (src[i+1] - src[i])

    def time(self, beat):
        return self._convert(beat, self.beats, self.seconds)

    def beat(self, seconds):
        return self._convert(seconds, self.seconds, self.beats)


def _profile(hits, duration):
    families, positions = Counter(), Counter()
    for _, objects in hits:
        for obj in objects:
            families[obj['kind']] += 1
            head = obj['text']
            if head.startswith('C'):
                continue  # Centre pads have no azimuth.
            positions[int(head[1] if head[0] in 'ABDE' else head[0])] += 1
    gaps = Counter(round((b - a) * 96) for (a, _), (b, _) in zip(hits, hits[1:]))
    return families, sum(families.values()) / duration, gaps, positions


def _distribution(counts):
    total = sum(counts.values())
    return Counter({k: v / total for k, v in counts.items()})


def _variation(left, right):
    p, q = _distribution(left), _distribution(right)
    return .5 * sum(abs(p[k] - q[k]) for k in p.keys() | q.keys())


def _ring_shift(left, right):
    """Circular earth mover distance, in fractions of a half turn."""
    if not left or not right:
        return None
    p, q = _distribution(left), _distribution(right)
    flow, edges = 0., []
    for key in range(1, 9):
        flow += p[key] - q[key]
        edges.append(flow)
    offset = median(edges)
    return sum(abs(x - offset) for x in edges) / 4


def _change(left, right):
    a, x, g, p = left
    b, y, h, q = right
    values = dict(family=_variation(a, b), density=abs(x - y) / max(x, y),
                  rhythm=_variation(g, h), position=_ring_shift(p, q))
    return {k: round(v, 6) if v is not None else None for k, v in values.items()}


def _average(rows):
    rows = list(rows)
    result = {}
    for k in rows[0] if rows else ():
        values = [r[k] for r in rows if r[k] is not None]
        result[k] = round(mean(values), 6) if values else None
    return result


def _paired_stats(rows):
    return dict(matched=len(rows), positive=sum(r['delta']['mean'] > 0 for r in rows),
                **{k: _average(r[k] for r in rows) for k in ('boundary', 'control', 'delta')})


def _evaluate(clock, sections, rests, first, last, duration):
    def near_eight(beat):
        return abs(beat - 8 * round(beat / 8)) < 1 - 1e-8

    def near_twelve(beat):
        seconds = clock.time(beat)
        return abs(beat - clock.beat(12 * round(seconds / 12))) < 1 - 1e-8

    @lru_cache(maxsize=None)
    def sample(beat):
        a, t, b = (clock.time(x) for x in (beat - 4, beat, beat + 4))
        if beat < 4 or beat + 4 > clock.beats[-1] or a < first or b > last:
            return 'edge'
        section = next((i for i, s in enumerate(sections)
                        if s['start_seconds'] <= a and s['end_seconds'] >= b), None)
        if section is None:
            return 'section_change'
        if sections[section]['label'] in ('start', 'end', 'rest', 'silence', 'unknown'):
            return 'unlabelled_or_silent'
        if any(start < b and end > a for start, end in rests):
            return 'rest'
        # Half-open supports: a hit exactly on the seam belongs to the right.
        i, j, k = (bisect_left(clock.attacks, x - 1e-8) for x in (beat - 4, beat, beat + 4))
        if min(j - i, k - j) < 3:
            return 'sparse'
        if clock.time(clock.attacks[j]) - clock.time(clock.attacks[j-1]) >= 1.5:
            return 'attack_gap'
        left = _profile(clock.hits[i:j], t - a)
        right = _profile(clock.hits[j:k], b - t)
        return section, _change(left, right)

    def summarize(points, near_other_grid):
        rows, excluded = [], Counter()
        for beat in points:
            point = sample(beat)
            if isinstance(point, str):
                excluded[point] += 1
                continue
            section, observed = point
            controls = []
            # Keep meter phase. Try one bar each side; only look farther if
            # both closest controls are ineligible. Avoid both historic grids.
            for distance in (4, 8, 12):
                for offset in (-distance, distance):
                    c = beat + offset
                    if near_eight(c) or near_twelve(c):
                        continue
                    control = sample(c)
                    if not isinstance(control, str) and control[0] == section:
                        controls.append((round(clock.time(c), 6), control[1]))
                if controls:
                    break
            if not controls:
                excluded['no_control'] += 1
                continue
            observed = observed.copy()
            baseline = _average(scores for _, scores in controls)
            # Compare the same dimensions on both sides of the pair. A
            # centre-only phrase has no angular data, not zero movement.
            if observed['position'] is None or baseline['position'] is None:
                observed['position'] = baseline['position'] = None
            for profile in (observed, baseline):
                profile['mean'] = round(mean(v for v in profile.values() if v is not None), 6)
            delta = {k: round(v - baseline[k], 6) if v is not None and
                     baseline[k] is not None else None for k, v in observed.items()}
            rows.append(dict(seconds=round(clock.time(beat), 6), beat=round(beat, 6),
                             section=sections[section]['label'], section_index=section,
                             near_other_grid=near_other_grid(beat),
                             controls=[s for s, _ in controls], boundary=observed,
                             control=baseline, delta=delta))
        ranked = sorted(rows, key=lambda r: -r['delta']['mean'])
        return dict(total=len(rows) + sum(excluded.values()), excluded=dict(excluded),
                    top=[r['seconds'] for r in ranked[:5] if r['delta']['mean'] > 0],
                    isolated=_paired_stats([r for r in rows if not r['near_other_grid']]),
                    points=rows, **_paired_stats(rows))

    every_eight = range(8, int(clock.beats[-1] - 1e-8) + 1, 8)
    every_twelve = (clock.beat(t) for t in range(12, int(duration - 1e-8) + 1, 12))
    return summarize(every_eight, near_twelve), summarize(every_twelve, near_eight)


def review(folder):
    """Return JSON-safe paired diagnostics, never a pass/fail or quality score."""
    folder = Path(folder)
    composition, labels = [json.loads((folder / name).read_text(encoding='utf-8-sig'))
                           for name in ('composition.json', 'music-labels.json')]
    difficulty = int(composition['difficulty'])
    text = (folder / 'maidata.txt').read_text(encoding='utf-8-sig')
    clock = _Clock(parse_chart(text, difficulty))
    sections = labels['sections']
    timing = composition.get('timing', {})
    duration = float(labels['seconds'])
    first = max(0., float(timing.get('first_active_seconds') or 0.))
    last = min(duration, float(timing.get('last_active_seconds') or duration))
    rests = list(labels.get('rests', []))
    rests.extend((s['start_seconds'], s['end_seconds']) for s in composition.get('segments', [])
                 if s.get('silence'))
    beats, seconds = _evaluate(clock, sections, rests, first, last, duration)
    return dict(policy='fixed_window_review_v1', difficulty=difficulty,
                audio_sha256=labels.get('audio_sha256'), first_beat_seconds=clock.seconds[0],
                scope='Paired descriptive changes only. Onset positions do not identify hands.',
                measures=dict(family='object type total variation',
                              density='absolute objects/second difference divided by larger rate',
                              rhythm='within-side inter-attack gap total variation at 96 ticks/beat',
                              position='circular onset pad transport / 4; centre omitted',
                              mean='unweighted available dimensions; delta = boundary minus control'),
                support_beats_per_side=4,
                controls='Same annotated span and meter phase, 1 to 3 bars away. '
                         'Isolated results exclude cuts within one beat of the other grid.',
                eight_beats=beats, twelve_seconds=seconds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--summary', action='store_true', help='omit per-cut arrays')
    args = parser.parse_args()
    result = review(args.folder)
    if args.summary:
        for grid in ('eight_beats', 'twelve_seconds'):
            del result[grid]['points']
    print(json.dumps(result, indent=2, allow_nan=False))
