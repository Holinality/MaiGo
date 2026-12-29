"""Soft cost for repeated excess short Touch phrases in a DX section."""
from fractions import Fraction
import math

_REST_SECONDS = 1.5  # Same continuity threshold as sequence_plan.


def _share(vector):
    # Index 4 in mct_v4_core.FIELDS is a fraction of objects, not attacks.
    if vector is None or len(vector) <= 4 or vector[4] is None:
        return None
    value = float(vector[4])
    return value if math.isfinite(value) and 0. <= value <= 1. else None


def _bounds(segment, events):
    """Use the audible clock, including Fit tempo changes and locked Audio."""
    if 'source_events' in segment:
        cells = segment['source_events']
        if len(cells) != len(events) or 'start' not in cells[0] or 'start' not in cells[-1]:
            return None
        return float(Fraction(cells[0]['start'])), float(Fraction(cells[-1]['start']))
    if 'start_seconds' not in segment or not segment.get('bpm'):
        return None
    beats = segment.get('when_beats')
    if beats is None:
        beats = events[0].get('beat'), events[-1].get('beat')
    if len(beats) == 0 or beats[0] is None or beats[-1] is None:
        return None
    base, step = segment['start_seconds'], 60. / segment['bpm']
    return base + float(Fraction(beats[0])) * step, base + float(Fraction(beats[-1])) * step


def _cluster(segment, row, share):
    stats, events = row.get('stats', {}), row.get('events')
    if not events or not stats.get('objects'):
        return None
    allowance = max(1, math.ceil(share * stats['objects'] - 1e-6))
    if stats.get('touches', 0) <= allowance:
        return None
    # A chord of Touch pads at one instant is one decorative gesture.
    # Count short pads for the share, but require at least two distinct attacks.
    pads = attacks = 0
    for event in events:
        count = sum(1 for token in event.get('objects', ())
                    if token and token[0] in 'ABCDE' and 'h' not in token)
        pads += count
        attacks += count > 0
    excess = pads - allowance
    if attacks < 2 or excess <= 0:
        return None
    bounds = _bounds(segment, events)
    return (excess, *bounds) if bounds else None


def prepare_spacing(index, segments, section_keys, targets, choices, composer):
    """Prepare one shortlist. Return a sparse cost map per path, or disable.

    The original candidates remain available. Only *new* excess is charged,
    and only after another excess in the same uninterrupted section.
    """
    if (getattr(composer, 'chart_type', None) != 'dx' or index < 1 or
            section_keys is None or targets is None or
            index >= min(len(segments), len(section_keys), len(targets)) or
            section_keys[index] is None or not choices):
        return None
    band = getattr(composer, 'band', None) or {}
    floor = _share(band.get('q05')) or 0.
    shares = {}
    for j in range(index, max(-1, index - 4), -1):
        if segments[j].get('silence') or section_keys[j] != section_keys[index]:
            break
        share = _share(targets[j])
        if share is None:
            break
        shares[j] = max(floor, share)
    if len(shares) < 2:
        return None
    candidates = {}
    for _, row in choices:
        cluster = _cluster(segments[index], row, shares[index])
        if cluster is not None:
            candidates[row['id']] = cluster
    if not candidates:
        return None

    # A beam often shares most of its prefix. Inspect each past row once
    # per position, even when a donor is mapped to different Fit clocks.
    cache = {}

    def cost_for_path(path):
        pressure = 0
        previous_end = following_start = None
        for j in range(index - 1, index - len(shares), -1):
            if j >= len(path) or not path[j]:
                break
            row = path[j]
            key = j, row['id']
            if key not in cache:
                cache[key] = _cluster(segments[j], row, shares[j])
            cluster = cache[key]
            if not cluster:
                break
            excess, start, end = cluster
            if previous_end is None:
                previous_end = end
            elif following_start - end >= _REST_SECONDS:
                break
            following_start = start
            pressure += min(2, excess)
        if not pressure:
            return {}
        # Permit catch-up when earlier sections have not supplied the
        # official whole-song Touch floor. Touch Holds count for this budget.
        debt = 0
        if floor:
            debt = max(0, math.ceil(sum(
                floor * row['stats'].get('objects', 0) - row['stats'].get('touches', 0)
                for row in path if row and row.get('stats')) - 1e-6))
        weight = .16 * min(3, pressure)
        return {key: min(1.2, weight * (extra - debt))
                for key, (extra, start, _) in candidates.items()
                if extra > debt and start - previous_end < _REST_SECONDS}

    return cost_for_path


def touch_targets(segments, dual, band, phrasing):
    """Attenuate runs of saturated predictions before retrieving DX rows.

    The reference is a whole-chart percentile, never a ceiling on one
    figure. One-off sweeps remain available. A sustained passage retains
    more headroom than a percussive one. The model's raw plan is immutable.
    """
    from bisect import bisect_right
    upper = _share((band or {}).get('q95'))
    if not upper or dual is None or dual.learned is None:
        return {}
    high = max(.30, 1.5*upper)
    raw = []
    for s in segments:
        start, end = s['start_seconds'], s['end_seconds']
        total = value = 0.
        if not s.get('silence') and s.get('source_events') != [] and s.get('when_beats') != ():
            for j in range(max(0,bisect_right(dual.starts,start)-1), len(dual.starts)):
                if dual.starts[j] >= end:
                    break
                seconds = max(0., min(end, dual.edges[j][-1])-max(start, dual.starts[j]))
                value += seconds * float(dual.learned[j,4])
                total += seconds
        raw.append(min(1.,max(0.,value/total)) if total else 0.)

    result = {}
    i = 0
    while i < len(raw):
        if raw[i] <= high:
            i += 1
            continue
        end = i+1
        while (end < len(raw) and raw[end] > high and
               segments[end].get('semantic_label') == segments[i].get('semantic_label') and
               segments[end]['start_seconds'] - segments[end-1]['end_seconds'] < .5):
            end += 1
        if end-i > 1:
            for j in range(i,end):
                start = segments[j]['start_seconds']
                drums, sustain = phrasing.get(start,(0.,0.))
                keep = (.85 + .65*sustain - .25*drums) / min(5, end-i+1)
                target = upper + (raw[j]-upper)*keep
                result[start] = dict(raw=raw[j], target=target, phrases=end-i)
        i = end
    return result
