"""MaiMuriDX slide-contact negatives at the original score's attack times."""
from bisect import bisect_left
from contextlib import redirect_stdout
from fractions import Fraction
from functools import lru_cache
import io
import json
from pathlib import Path
import re

from chart_schema_v3 import ALPHABET
from mct_harness.native_state import NativeStateKernel
from mct_harness.static_masks import compile_static

_CONTROL = re.compile(r'^(?:\([^)]+\)|\{[^}]+\})*')
_KEY_TOKENS = tuple(ALPHABET.index(str(key)) + 3 for key in range(1, 9))
# Ignore tiny differences between the two parsers' representations of time.
_TICK_GUARD = 1e-5


@lru_cache(maxsize=1)
def _kernel():
    checked = Path(__file__).with_name('muri-checker.json')
    if checked.is_file():
        engine = json.loads(checked.read_text(encoding='utf-8'))['engine']
    else:
        # The desktop initializes its local paths on startup. Standalone
        # workers may be launched before the first desktop session.
        engine = checked.with_name('checker')
        if not (engine / 'UPSTREAM.json').is_file() or not (engine / 'judge.py').is_file():
            raise FileNotFoundError('缺少 MaiMuriDX 检查器，请先运行一键配置环境或 tools/fetch_checker.py')
    return NativeStateKernel(engine, difficulty=5)


def _slide_intervals(packet):
    """The same pad/time predicates used by StaticMaskKernel for taps and holds."""
    intervals = [[] for _ in range(8)]
    span = packet['collide_threshold']
    extra = packet['collide_extra_delta']
    head = packet['tap_on_slide_threshold']
    for wifi, key, end, shoot, finish, critical, *entries in packet['slides']:
        intervals[int(key) % 8].append((shoot + head, shoot + span))
        tail = int(end) % 8
        if wifi:
            start = max(critical - extra, shoot + head)
            stop = min(max(critical + span, finish + extra), finish + span)
            for pad in (tail, (tail - 1) % 8, (tail + 1) % 8):
                intervals[pad].append((start, stop))
        else:
            intervals[tail].append((critical + span, finish + extra))
            for index in range(0, len(entries), 4):
                pad, _, start, stop = entries[index:index + 4]
                if pad >= 0:
                    intervals[int(pad)].append((start, min(stop, finish + span)))
    return intervals


def _merge_intervals(entries):
    merged = []
    for lo, hi in sorted(entries):
        lo += _TICK_GUARD
        hi -= _TICK_GUARD
        if lo >= hi:
            continue
        if merged and merged[-1][1] > lo:
            lo, previous_hi = merged.pop()
            hi = max(hi, previous_hi)
        merged.append((lo, hi))
    return tuple(lo for lo, _ in merged), tuple(hi for _, hi in merged)


def _inside(intervals, tick):
    starts, ends = intervals
    index = bisect_left(starts, tick) - 1
    return index >= 0 and tick < ends[index]


def annotate(cells, rows):
    """Append sparse counterfactuals to existing windows without changing audio.

    Only moves of the current tap/hold's starting key are considered. Existing
    source conflicts are exempt. If native and training time grids disagree on
    any tap/hold, the chart is skipped instead of assigning mismatched targets.
    """
    if not any(obj['kind'] == 'slide' for c in cells for obj in c['objects']):
        return 0, 0
    if any('{#' in c['text'] or '{#' in c['controls'] for c in cells):
        return 0, 1

    kernel = _kernel()
    body = cells[0]['controls'] + ''.join(c['text'] for c in cells) + 'E'
    offset = float(Fraction(cells[0]['start']))
    try:
        with redirect_stdout(io.StringIO()):
            native = kernel.parser.parse_simai_chart(body, offset)
    except ValueError:
        return 0, 1
    packet = compile_static(native, kernel.core)
    # Native Simai also exposes the slide heads as taps. Do not include them
    # in the alignment comparison or teach a tap rule at a slide-head token.
    # Use a sorted list per key/type to handle both simple notes and EACH.
    moments = {}
    for kind, _, tick, _, key in packet['simple']:
        if key > 0:
            moments.setdefault((kind, int(key)), []).append(tick)
    for clock in moments.values():
        clock.sort()
    for cell in cells:
        tick = float(Fraction(cell['start'])) * kernel.core.JUDGE_TPS
        for obj in cell['objects']:
            if obj['kind'] not in ('tap', 'hold'):
                continue
            clock = moments.get((int(obj['kind'] == 'hold'), int(obj['text'][0])), ())
            index = bisect_left(clock, tick - _TICK_GUARD)
            if index == len(clock) or clock[index] > tick + _TICK_GUARD:
                return 0, 1

    intervals = [_merge_intervals(entries) for entries in _slide_intervals(packet)]
    by_start = {c['start']: i for i, c in enumerate(cells)}
    count = 0
    for row in rows:
        index = by_start[row['start']]
        cursor = len(cells[index]['controls'])
        end = Fraction(row['end'])
        marks = set()
        for i in range(index, len(cells)):
            cell = cells[i]
            time = Fraction(cell['start'])
            if time >= end:
                break
            if cell['objects']:
                tick = float(time) * kernel.core.JUDGE_TPS
                keys = [_inside(entries, tick) for entries in intervals]
                pos = cursor + _CONTROL.match(cell['text']).end()
                for obj in cell['objects']:
                    raw = obj['text']
                    if obj['kind'] in ('tap', 'hold') and not keys[int(raw[0]) % 8]:
                        if row['tokens'][pos] != _KEY_TOKENS[int(raw[0])-1]:
                            raise ValueError('缓存触键位置与源谱不一致，请重新切片')
                        marks.update((pos, token) for key, token in enumerate(_KEY_TOKENS, 1)
                                     if keys[key % 8])
                    pos += len(raw) + 1
            cursor += len(cell['text'])
        if marks:
            prior = {tuple(pair) for pair in row['forbidden_tokens']}
            count += len(marks - prior)
            row['forbidden_tokens'] = sorted(prior | marks)
    return count, 0
