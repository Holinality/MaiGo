"""Report measurable chart structure and configuration overlap.

Pattern comparisons preserve the grouping of simultaneous objects. Each window
uses a single D8 transformation for all four attacks. Timed comparisons preserve
beat gaps and semantic durations; geometry comparisons allow changed rhythm.
"""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

from chart_geometry_v4 import transform_text
from chart_schema_v2 import note_timing, read_text
from chart_schema_v3 import parse_chart
from mct_v4_core import FIELDS, metrics, phrase_events


WINDOW_ATTACKS = 4
MAX_WINDOW_BEATS = 8
TRANSFORMS = tuple((rotation, mirror) for mirror in (False, True) for rotation in range(8))
DURATION = re.compile(r'\[[^\]]+\]')
SLIDE_HEAD = re.compile(r'^[1-8][bx]*')
PROFILE_METRICS = (0, 1, 2, 3, 4, 5, 8)


def _timed_token(obj, bpm):
    hold = obj['kind'] in ('hold', 'touch_hold')

    def duration_signature(match):
        wait, duration = note_timing(match[0], bpm, allow_zero=hold)
        # A Hold has no pre-movement wait. Slash is inside the bracket and is
        # part of our fingerprint representation, not Simai to be rendered.
        return f'[{duration}]' if hold else f'[{wait};{duration}]'

    return DURATION.sub(duration_signature, obj['text'])


def _ordered_branches(token):
    if '*' not in token:
        return token
    head = SLIDE_HEAD.match(token)
    return head[0] + '*'.join(sorted(token[head.end():].split('*')))


@lru_cache(maxsize=8192)
def _pattern_variants(tokens):
    return tuple(
        tuple(sorted(_ordered_branches(transform_text(token, rotation, mirror)) for token in tokens))
        for rotation, mirror in TRANSFORMS
    )


def _pattern_windows(cells):
    attacks = [cell for cell in cells if cell['objects']]
    patterns = {'timed': Counter(), 'geometry': Counter()}
    locations = defaultdict(list)

    points = []
    for cell in attacks:
        objects = cell['objects']
        timed = tuple(sorted(_timed_token(obj, cell['bpm']) for obj in objects))
        # Drop cosmetic scoring flags for geometry-only comparison. Retain
        # h, touch zones, branch topology, route shapes and all key positions.
        geometry = tuple(sorted(re.sub('[bxf]', '', DURATION.sub('', obj['text'])) for obj in objects))
        points.append((Fraction(cell['beat']), float(Fraction(cell['start'])), _pattern_variants(timed), _pattern_variants(geometry)))

    for index in range(len(points) - WINDOW_ATTACKS + 1):
        window = points[index:index + WINDOW_ATTACKS]
        start = window[0][0]
        if window[-1][0] - start > MAX_WINDOW_BEATS:
            continue
        gaps = tuple(point[0] - start for point in window)
        timed = (gaps, min(zip(*(point[2] for point in window))))
        geometry = min(zip(*(point[3] for point in window)))
        patterns['timed'][timed] += 1
        patterns['geometry'][geometry] += 1
        locations[timed].append(window[0][1])
    return patterns, locations


def _comparison(candidate, reference):
    total = sum(candidate.values())
    ref_total = sum(reference.values())
    matched = sum((candidate & reference).values())
    covered = sum(count for key, count in candidate.items() if key in reference)
    comparable = bool(total and ref_total)
    return {
        'candidate_windows': total,
        'reference_windows': ref_total,
        'shared_windows': matched,
        'overlap_score': round(100 * matched / total, 2) if comparable else None,
        'candidate_coverage': round(100 * covered / total, 2) if comparable else None,
    }


def _profile_match(stats, manifest, level, chart_type):
    if not manifest or level is None:
        return None
    # Legacy unpartitioned banks do not provide a comparable chart-type band.
    bands = manifest.get('bands_by_type', {}).get(chart_type, {})
    nearby = [key for key in bands if abs(float(key) - level) <= 0.75]
    if not nearby:
        return None
    key = min(nearby, key=lambda value: (abs(float(value) - level), float(value)))
    band = bands[key]
    if band.get('count', 0) < 10:
        return None
    rows = {}
    penalties = []
    for index in PROFILE_METRICS:
        if index == 4 and chart_type != 'dx':
            continue
        value = stats['vector'][index]
        lower, upper = band['q05'][index], band['q95'][index]
        slack = 1 / max(1, stats['objects']) if index in (2, 3, 4, 8) else 0
        center = (lower + upper) * .5
        half = max((upper - lower) * .5, slack, .01)
        distance = max(0., abs(value - center) - half)
        if abs(value - center) <= half + slack:
            metric_score = 100. - 12. * min(1., abs(value - center) / half)
        else:
            metric_score = max(0., 88. - 55. * distance / max(half, .01))
        penalties.append(metric_score)
        rows[FIELDS[index]] = {
            'value': value,
            'range': [lower, upper],
            'within_range': lower - slack <= value <= upper + max(slack, 1e-6),
            'score': round(metric_score, 2),
        }
    return {
        'score': round(sum(penalties) / len(penalties), 2),
        'reference_level': float(key),
        'reference_charts': band['count'],
        'chart_type': chart_type,
        'metrics': rows,
    }


def _onset_alignment(cells, onset_times, tolerance_seconds):
    if onset_times is None:
        return None
    tolerance_seconds = float(tolerance_seconds)
    if not math.isfinite(tolerance_seconds) or tolerance_seconds <= 0:
        raise ValueError('采音对齐容差必须是有限正数')
    times = [float(t) for t in onset_times]
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError('起音时间必须是有限非负秒数')
    times = sorted(set(times))
    if not times:
        return None
    attacks = sorted(float(Fraction(cell['start'])) for cell in cells if cell['objects'])
    if not attacks:
        return None
    errors = []
    for when in attacks:
        insertion = bisect_left(times, when)
        nearby = times[max(0, insertion - 1):insertion + 1]
        errors.append(min(abs(when - other) for other in nearby))
    matched = sum(error <= tolerance_seconds for error in errors)
    one_to_one = {}
    for milliseconds in (25, 50):
        tolerance = milliseconds / 1000
        attack = peak = paired = 0
        # Matching the earliest compatible pair maximizes the number of pairs
        # for sorted time series with a constant tolerance.
        while attack < len(attacks) and peak < len(times):
            delta = attacks[attack] - times[peak]
            if delta < -tolerance:
                attack += 1
            elif delta > tolerance:
                peak += 1
            else:
                paired += 1
                attack += 1
                peak += 1
        one_to_one[str(milliseconds)] = {
            'pairs': paired,
            'precision': round(paired / len(attacks), 6),
            'recall': round(paired / len(times), 6),
            'f1': round(2 * paired / (len(attacks) + len(times)), 6),
        }
    return {
        'score': round(100 * matched / len(errors), 2),
        'matched_attacks': matched,
        'attacks': len(errors),
        'detected_onsets': len(times),
        'tolerance_ms': tolerance_seconds * 1000,
        'median_nearest_onset_ms': round(1000 * sorted(errors)[len(errors) // 2], 2),
        'one_to_one_acoustic_by_tolerance_ms': one_to_one,
    }


def _playability(text, validation):
    result = {'state': 'unverified'}
    if validation is None:
        return result
    if hashlib.sha256(text.encode('utf-8')).hexdigest() != validation.get('content_sha256'):
        result['reason'] = 'checker_content_mismatch'
        return result
    for key in ('static_count', 'dynamic_count', 'parse_errors'):
        result[key] = validation.get(key)
    if validation.get('passed') is True and all(result[key] == 0 for key in ('static_count', 'dynamic_count', 'parse_errors')):
        result['state'] = 'passed'
    elif validation.get('playability') == 'rejected':
        result['state'] = 'rejected'
    return result


def score_chart(text, difficulty, *, manifest=None, level=None, chart_type='dx',
                references=None, validation=None, onset_times=None, onset_tolerance_seconds=.07,
                audio=None, sections=None, style_sources=None, hand_flow_report=None,
                human_report=None):
    """Build a JSON-ready score report from a complete Simai chart.

    References map a name to chart text or to (chart text, difficulty). Audio
    onsets, when supplied, must be independent observations in audio seconds.
    Similarity percentages are descriptive and do not change the technical score.
    """
    if chart_type not in ('standard', 'dx'):
        raise ValueError('谱面类型必须是 standard 或 dx')
    if level is not None and not math.isfinite(level):
        raise ValueError('定数必须是有限数值')
    cells = parse_chart(text, difficulty)
    beats = Fraction(cells[-1]['end_beat'])
    stats = metrics(phrase_events(cells, 0, beats), beats)
    patterns, locations = _pattern_windows(cells)
    count = sum(patterns['timed'].values())
    unique = len(patterns['timed'])
    repeated = [times for times in locations.values() if len(times) > 1]
    repeated.sort(key=lambda times: (-len(times), times[0]))
    configuration = {
        'window_attacks': WINDOW_ATTACKS,
        'max_window_beats': MAX_WINDOW_BEATS,
        'windows': count,
        'unique_timed_windows': unique,
        'unique_geometry_windows': len(patterns['geometry']),
        'repeated_timed_windows': count - unique,
        'top_repetitions': [{'occurrences': len(times), 'start_seconds': times[:8]} for times in repeated[:5]],
        'references': {},
    }
    for name, spec in (references or {}).items():
        reference_text, reference_difficulty = (spec, difficulty) if isinstance(spec, str) else spec
        reference, _ = _pattern_windows(parse_chart(reference_text, reference_difficulty))
        configuration['references'][name] = {
            'timed': _comparison(patterns['timed'], reference['timed']),
            'geometry': _comparison(patterns['geometry'], reference['geometry']),
        }

    dimensions = {
        'configuration_variety': {'score': round(100 * unique / count, 2), 'windows': count} if count else None,
        'difficulty_profile': _profile_match(stats, manifest, level, chart_type),
        'onset_alignment': _onset_alignment(cells, onset_times, onset_tolerance_seconds),
    }
    from human_likeness import analyze as human_analyze
    human = human_report or human_analyze(
        difficulty=difficulty, cells=cells, audio=audio, sections=sections,
        style_sources=style_sources, hand_flow_report=hand_flow_report,
    )
    dimensions['human_likeness'] = dict(human)
    included = [name for name, dimension in dimensions.items() if dimension is not None]
    technical_weights = {
        'configuration_variety': .15,
        'difficulty_profile': .35,
        'onset_alignment': .40,
    }
    technical = sum(
        technical_weights[name] * (dimensions[name]['score'] if dimensions[name] is not None else 50.)
        for name in technical_weights
    )
    human_score = float(human['score'])
    raw = .30 * technical + .70 * human_score
    calibration_power = 1.45
    calibrated = 100. * (max(0., raw) / 100.) ** calibration_power

    playability = _playability(text, validation)
    caps = []
    if playability['state'] == 'rejected':
        caps.append(35.)
    elif playability['state'] != 'passed':
        caps.append(72.)
    thresholds = (
        ('hand_ergonomics', 55., 65.),
        ('phrase_flow', 55., 68.),
        ('motif_grammar', 52., 58.),
        ('pulse_hierarchy', 45., 65.),
        ('emotional_contour', 35., 68.),
        ('charter_style', 35., 70.),
    )
    for name, minimum, cap in thresholds:
        dimension = human['dimensions'].get(name)
        if dimension is not None and dimension['score'] < minimum:
            caps.append(cap)
    if human['confidence'] < .72:
        caps.append(72.)
    if dimensions['onset_alignment'] is not None and dimensions['onset_alignment']['score'] < 58.:
        caps.append(70.)
    if human['dimensions']['emotional_contour'] is None:
        caps.append(76.)
    final_score = min([calibrated] + caps) if included or human_score else None
    return {
        'schema': 'mct-chart-score/2-human-calibrated',
        'score': round(final_score, 2) if final_score is not None else None,
        'raw_calibrated_score': round(calibrated, 2),
        'calibration_power': calibration_power,
        'score_caps': [round(value, 2) for value in caps],
        'score_basis': included,
        'technical_score': round(technical, 2),
        'human_score': round(human_score, 2),
        'human_confidence': human['confidence'],
        'dimensions': dimensions,
        'configuration': configuration,
        'playability': playability,
        'metrics': stats,
        'limitations': [
            '总分融合技术分与拟人分；拟人维度包含BPM脉冲、乐句、手顺、动机、情感和谱师风格。',
            '缺失的拟人证据按中性分处理并限制最高分，不用其他维度自动补齐到90分。',
            '采音对齐只比较检测到的起音，留白、切分与长音仍需结合音乐判断。',
            '相似度只度量已选参考谱的配置重合，判断原创性仍需来源与人工核对。',
            '这是启发式风险分，不等同于真实玩家试玩或专业谱师评审。',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description='谱面评分和配置相似度')
    parser.add_argument('chart', type=Path, help='待评估的 maidata.txt')
    parser.add_argument('--difficulty', type=int, choices=range(1, 8), default=5)
    parser.add_argument('--chart-type', choices=('standard', 'dx'), default='dx')
    parser.add_argument('--level', type=float)
    parser.add_argument('--manifest', type=Path, help='配置库的 manifest.json')
    parser.add_argument('--reference', type=Path, action='append', default=[], help='可重复提供参考谱面')
    parser.add_argument('--reference-difficulty', type=int, choices=range(1, 8), help='参考谱难度，默认与待评谱相同')
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding='utf-8')) if args.manifest else None
    references = {str(path): (read_text(path), args.reference_difficulty or args.difficulty) for path in args.reference}
    try:
        result = score_chart(read_text(args.chart), args.difficulty, manifest=manifest,
                             chart_type=args.chart_type, level=args.level, references=references)
    except (OSError, ValueError) as exc:
        parser.exit(2, f'评分失败：{exc}\n')
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
