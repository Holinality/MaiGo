"""Read-only diagnostics for the actual simai text, independent of planner logs."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from math import ceil
from pathlib import Path

from chart_geometry_v4 import transform_text
from chart_schema_v2 import read_text
from chart_schema_v3 import parse_chart
from hand_flow import contacts, _performance_report


def rhythm_counts(attacks):
    """Compare the current bar target and eight-beat retrieval bin conventions."""
    counts = Counter(attacks=0, off_sixteenth=0, different_bins=0, third_or_sixth=0)
    for cell in attacks:
        beat = Fraction(cell['beat']) % 8
        position = beat * 4
        counts['attacks'] += 1
        counts['off_sixteenth'] += position.denominator != 1
        counts['third_or_sixth'] += beat.denominator in (3, 6)
        counts['different_bins'] += int(position) != min(31, round(float(position)))
    return dict(counts)


def exact_echoes(attacks, end_beat):
    """Find strict geometric echoes on the eight-beat grid, without inferring intent."""
    groups = defaultdict(list)
    for cell in attacks:
        beat = Fraction(cell['beat'])
        groups[beat // 2].append((beat % 2, sorted(obj['text'] for obj in cell['objects'])))

    def mapped(group, rotation, mirror):
        return [(beat, sorted(transform_text(t, rotation, mirror) for t in notes))
                for beat, notes in group]

    echoes = []
    for index in range(end_beat // 8):
        a, b, echo, c = [groups.get(4 * index + offset) for offset in range(4)]
        if not all((a, b, echo, c)) or len(a) < 2 or a == echo:
            continue
        for style, rotation, mirror in (('left_right', 7, True), ('rotation_180', 4, False)):
            if mapped(a, rotation, mirror) == echo:
                echoes.append(dict(start_beat=8 * index, style=style,
                                   changed_ending=c != mapped(b, rotation, mirror)))
                break
    return echoes


def audit_chart(text, slot=5):
    cells = parse_chart(text, slot)
    end_beat = Fraction(cells[-1]['end_beat'])
    if end_beat > 400000:
        raise ValueError('小节数超过 100000，请检查 BPM 和分音符设置')
    attacks = [cell for cell in cells if cell['objects']]
    # Use cell timestamps even inside a bar with a tempo change. A Slide
    # launch may fall in a rest or in the next bar, after the last attack.
    events = [dict(bpm=cell['bpm'], objects=[obj['text'] for obj in cell['objects']])
              for cell in attacks]
    timeline = contacts(dict(events=events), dict(source_events=attacks), performance=True)
    hand = _performance_report(timeline, limit=None)
    hand['timeline'] = sorted(hand.pop('highest_pressure'), key=lambda point: point['start_seconds'])
    hand['flagged_per_1000'] = round(1000 * hand['flagged_instants'] / max(hand['instants'], 1), 2)
    # Four-beat bars measured from chart beat zero, including empty bars.
    # No inference about musical downbeats or ABAC decisions is made here.
    bars = [dict(bar=i + 1, attacks=0, objects=0, each=0, slides=0, holds=0, touches=0)
            for i in range(ceil(end_beat / 4))]
    for cell in attacks:
        row = bars[Fraction(cell['beat']) // 4]
        row['attacks'] += 1
        row['objects'] += len(cell['objects'])
        row['each'] += len(cell['objects']) > 1
        for obj in cell['objects']:
            row['slides'] += obj['kind'] == 'slide'
            row['holds'] += obj['kind'] in ('hold', 'touch_hold')
            row['touches'] += obj['kind'] in ('touch', 'touch_hold')
    return dict(slot=slot, rhythm=rhythm_counts(attacks), hand=hand, bars=bars,
                exact_echoes=exact_echoes(attacks, end_beat))


def main():
    parser = argparse.ArgumentParser(description='复查成谱的逐小节物量、节奏分格和手顺软提示')
    parser.add_argument('chart', type=Path, help='maidata.txt')
    parser.add_argument('--slot', type=int, default=5)
    args = parser.parse_args()
    if not args.chart.is_file():
        parser.error('找不到谱面文件')
    try:
        report = audit_chart(read_text(args.chart), args.slot)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
