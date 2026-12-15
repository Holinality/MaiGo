"""Record the selected Fit inputs and check the published attack clock exactly."""
from fractions import Fraction
import hashlib
from itertools import groupby
from pathlib import Path

from chart_schema_v2 import field, read_text
from chart_schema_v3 import parse_chart
from generation_permits import sha256


def _attacks(cells):
    # An EACH still occupies a single attack. Keep leading rests, fractional
    # subdivisions, changes of tempo and per-slot offsets on the actual clock.
    times = [Fraction(cell['start']) for cell in cells if cell['objects']]
    if not times:
        raise ValueError('Fit 谱面没有有效采音点')
    return times


def _clock_digest(times):
    return hashlib.sha256('\n'.join(map(str, times)).encode('ascii')).hexdigest()


def _require_clock(expected, actual):
    if len(expected) != len(actual):
        raise ValueError(f'Fit 采音数量不符，期望 {len(expected)} 点，实际 {len(actual)} 点')
    for index, (left, right) in enumerate(zip(expected, actual), 1):
        if left != right:
            raise ValueError(
                f'Fit 第 {index} 个采音点绝对时间不符，期望 {left} 秒，实际 {right} 秒'
                f'（相差 {float((right - left) * 1000):+.6f} 毫秒）'
            )


def describe_fit_input(source_path, audio_path, difficulty, cells):
    """Describe raw input and the clock after any explicit offset override.

    Only a uniform change to the chart origin is allowed at input time.
    Never infer an offset from the first note, which may follow a pickup rest.
    """
    source_path = Path(source_path).resolve()
    audio_path = Path(audio_path).resolve()
    source = read_text(source_path)
    original = parse_chart(source, difficulty)
    raw_times = _attacks(original)
    active_times = _attacks(cells)
    source_offset = Fraction(original[0]['start'])
    applied_offset = Fraction(cells[0]['start'])
    delta = applied_offset - source_offset
    _require_clock([t + delta for t in raw_times], active_times)
    return dict(
        source_path=str(source_path), source_sha256=sha256(source_path),
        audio_path=str(audio_path), audio_sha256=sha256(audio_path),
        title=field(source, 'title'), designer=field(source, f'des_{difficulty}') or field(source, 'des'),
        difficulty=int(difficulty), source_level=field(source, f'lv_{difficulty}'),
        cells=len(original), attacks=len(raw_times),
        source_offset=float(source_offset), applied_offset=float(applied_offset), offset_delta=float(delta),
        source_first_attack=float(raw_times[0]), source_last_attack=float(raw_times[-1]),
        first_attack=float(active_times[0]), last_attack=float(active_times[-1]),
        source_clock_sha256=_clock_digest(raw_times), clock_sha256=_clock_digest(active_times),
    )


def verify_fit_clock(cells, output_text, difficulty):
    """Reject missing, extra or shifted attacks, even a constant global shift."""
    _require_clock(_attacks(cells), _attacks(parse_chart(output_text, difficulty)))


def fit_segments(source,difficulty,audio,*,cells=None):
    if cells is None:
        cells=parse_chart(source,difficulty)
    segments=[]
    for begin,items in groupby(cells,key=lambda c:8*(Fraction(c['beat'])//8)):
        group=list(items)
        segments.append(dict(start_seconds=float(Fraction(group[0]['start'])),end_seconds=float(Fraction(group[-1]['end'])),
                             bpm=group[0]['bpm'],begin_beat=begin,cells=group,
                             source_events=[c for c in group if c['objects']]))
    return segments
