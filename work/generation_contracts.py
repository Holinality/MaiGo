"""Pure, testable inference contracts. These are not a playability checker."""
from fractions import Fraction
from math import gcd
from functools import lru_cache
import json
from pathlib import Path
from chart_schema_v2 import FIELD_SIZES, KINDS, MAX_SLOTS, TICKS_PER_BEAT

@lru_cache(maxsize=1)
def slide_routes():
    return tuple(tuple(row) for row in json.loads(Path(__file__).with_name('slide_routes.json').read_text(encoding='utf-8'))['routes'])


def canonicalize(row):
    """Match training's empty-object encoding, not unconstrained head outputs."""
    result = {name: 0 for name in FIELD_SIZES}
    for name in ('shift', 'stop', 'slot_count'):
        result[name] = row[name]
    for slot in range(row['slot_count'] if not row['stop'] else 0):
        kind = KINDS[row[f'kind_{slot}']]
        attrs = ['kind', 'break', 'ex']
        if kind in ('tap', 'hold', 'slide'):
            attrs += ['key']
        if kind in ('hold', 'slide', 'touch_hold'):
            attrs += ['duration']
        if kind == 'slide':
            attrs += ['shape', 'end', 'wait']
            from chart_schema_v2 import SHAPES
            if SHAPES[row[f'shape_{slot}']] == 'V':
                attrs += ['via']
        if kind in ('touch', 'touch_hold'):
            attrs += ['zone', 'index']
        for attr in attrs:
            result[f'{attr}_{slot}'] = row[f'{attr}_{slot}']
    return result


def exact_grid(by_tick, bpm, changes=None):
    """Choose divisors using actual ticks/bar; never floor a note into a cell."""
    changes = dict(changes or {})
    changes.setdefault(0, bpm)
    bar = 4 * TICKS_PER_BEAT
    lines = []
    for start in range(0, max(max(by_tick, default=0), max(changes)) + bar, bar):
        positions = {t for t in by_tick.keys() | changes.keys() if start <= t < start + bar}
        unit = bar
        for tick in positions:
            if not isinstance(tick, int) or tick < 0:
                raise ValueError('Timeline must contain non-negative integer ticks')
            unit = gcd(unit, tick - start)
        division = bar // unit
        cells = []
        for tick in range(start, start + bar, unit):
            tempo = f'({changes[tick]:.12g})' if tick in changes else ''
            cells.append(tempo + by_tick.get(tick, ''))
        lines.append(f'{{{division}}}' + ','.join(cells) + ',')
    return '\n'.join(lines)


def fit_spans(ticks, step_beats=40, context_beats=80, max_events=512):
    """Commit disjoint event windows, with matching local audio context."""
    if ticks != sorted(set(ticks)) or any(t < 0 for t in ticks):
        raise ValueError('Fit timestamps must be unique and ordered')
    if not ticks:
        raise ValueError('Fit source is empty')
    step = step_beats * TICKS_PER_BEAT
    context = context_beats * TICKS_PER_BEAT
    for start in range(0, ticks[-1] + 1, step):
        owned = [t for t in ticks if start <= t < start + step]
        if len(owned) > max_events:
            raise ValueError('Fit window exceeds trained event capacity')
        if owned:
            yield start, start + context, owned
