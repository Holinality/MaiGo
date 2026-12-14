"""Human-likeness diagnostics for complete maimai charts.

These are heuristic, inspectable scores rather than claims of human authorship.
They cover pulse hierarchy, phrase flow, hand movement, motif grammar, emotional
contour, and charter/tempo coherence.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
import math

import numpy as np

from chart_schema_v3 import parse_chart, parse_object
from hand_flow import HandFlow
from mct_v4_core import HOP, SR, phrase_events


PHRASE_BEATS = 8
ALLOWED_DIVISIONS = frozenset((1, 2, 4, 8, 12, 16, 24))


def _clip(value, low=0., high=100.):
    return float(min(high, max(low, value)))


def _cell_phrases(cells, width=PHRASE_BEATS):
    groups = defaultdict(list)
    for cell in cells:
        if not cell['objects']:
            continue
        begin = int(Fraction(cell['beat']) // width) * width
        groups[begin].append(cell)
    return [(Fraction(begin), groups[begin]) for begin in sorted(groups)]


def _opening_grid_offset(cells, beats):
    """Recognize a short empty timing adjustment before a sustained grid.

    A Fit chart may have a single {64}, after several whole bars of rest.
    Use that rest's length, never the first attack, as the shift. A pickup
    can then remain a pickup. Leave ambiguous and changing grids alone.
    """
    if len(beats) < 8 or beats[-1] - beats[0] < 4:
        return Fraction(0)
    for index, cell in enumerate(cells):
        if cell['objects']:
            break
        start = Fraction(cell['beat'])
        shift = Fraction(cell.get('end_beat', start)) - start
        if not 0 < shift <= Fraction(1, 16) or (start * 8).denominator != 1:
            continue
        # A run of fine subdivisions can be an intentional syncopation.
        following = cells[index + 1]
        following_start = Fraction(following['beat'])
        duration = Fraction(following.get('end_beat', following_start)) - following_start
        if duration >= Fraction(1, 8) and all(
                ((beat - shift) * 8).denominator == 1 for beat in beats):
            return shift
        break
    return Fraction(0)


def _pulse_score(cells):
    attacks = [cell for cell in cells if cell['objects']]
    if not attacks:
        return dict(score=0., attacks=0, reason='no attacks')
    beats = sorted({Fraction(cell['beat']) for cell in attacks})
    shift = _opening_grid_offset(cells, beats)
    family = Counter()
    for cell in attacks:
        phase = (Fraction(cell['beat']) - shift) % 1
        if phase == 0:
            family['strong'] += 1
        elif phase == Fraction(1, 2):
            family['half'] += 1
        elif phase in (Fraction(1, 4), Fraction(3, 4)):
            family['quarter'] += 1
        elif phase.denominator == 8:
            family['eighth'] += 1
        else:
            family['complex'] += 1
    count = len(attacks)
    strength = (
        family['strong'] + .72 * family['half'] + .48 * family['quarter']
        + .24 * family['eighth'] + .08 * family['complex']
    ) / count
    gaps = []
    for left, right in zip(beats, beats[1:]):
        gap = right - left
        divisor = math.gcd(4 * gap.denominator, gap.numerator)
        gaps.append(4 * gap.denominator // divisor in ALLOWED_DIVISIONS)
    gap_score = sum(gaps) / len(gaps) if gaps else 1.
    phrases = _cell_phrases(cells)
    bounded = 0
    for begin, phrase in phrases:
        first = min(Fraction(cell['beat']) - begin for cell in phrase)
        bounded += first < 1
    boundary = bounded / len(phrases) if phrases else 0.
    dominant = max(family.values()) / count
    mechanical = max(0., dominant - .82) * 45.
    score = 100. * (.55 * strength + .25 * gap_score + .20 * boundary) - mechanical
    return dict(
        score=round(_clip(score), 2),
        attacks=count,
        phase_offset_beats=float(shift),
        phase_families=dict(family),
        pulse_strength=round(strength, 4),
        allowed_gap_ratio=round(gap_score, 4),
        phrase_boundary_ratio=round(boundary, 4),
        dominant_phase_penalty=round(mechanical, 2),
    )


def _phrase_rows(cells, width=PHRASE_BEATS):
    rows = []
    for begin, phrase in _cell_phrases(cells, width):
        events = phrase_events(cells, begin, begin + width)
        if not events:
            continue
        first = phrase[0]
        source_events = [
            {'start': str(cell['start']), 'bpm': float(cell['bpm'])}
            for cell in phrase
        ]
        segment = {
            'start_seconds': float(Fraction(first['start'])),
            'end_seconds': float(Fraction(phrase[-1]['end'])),
            'bpm': float(first['bpm']),
            'source_events': source_events,
        }
        rows.append(dict(
            id=f'phrase-{begin}',
            events=events,
            cells=phrase,
            begin=begin,
            segment=segment,
        ))
    return rows


def _phrase_flow_score(cells):
    rows = _phrase_rows(cells)
    if not rows:
        return dict(score=0., phrases=0, reason='no phrases')
    roughness = []
    densities = []
    empty_openings = 0
    for row in rows:
        counts = [0, 0, 0, 0]
        for cell in row['cells']:
            offset = Fraction(cell['beat']) - row['begin']
            counts[min(3, max(0, int(offset // 2)))] += 1
        density = np.asarray(counts, dtype=float)
        mean = float(density.mean())
        densities.append(mean)
        if mean > 0:
            roughness.append(float(np.abs(np.diff(density)).mean() / (mean + .25)))
        empty_openings += counts[0] == 0
    boundary = [
        abs(right - left) / (left + right + .5)
        for left, right in zip(densities, densities[1:])
    ]
    rough = float(np.mean(roughness)) if roughness else 1.
    jump = float(np.mean(boundary)) if boundary else 0.
    abrupt = sum(value > .72 for value in boundary) / max(1, len(boundary))
    opening = empty_openings / len(rows)
    score = 100. - 48. * min(1., rough / 1.25) - 24. * abrupt - 12. * opening
    return dict(
        score=round(_clip(score), 2),
        phrases=len(rows),
        within_phrase_roughness=round(rough, 4),
        mean_boundary_change=round(jump, 4),
        abrupt_boundary_ratio=round(abrupt, 4),
        phrases_without_two_beat_opening=round(opening, 4),
    )


def _hand_score(cells, supplied=None):
    rows = _phrase_rows(cells)
    flow = HandFlow(performance=True)
    segments = [row['segment'] for row in rows]
    phrase_costs = [flow.phrase(index, segment, row)[1]
                    for index, (segment, row) in enumerate(zip(segments, rows))]
    route = flow.report(segments, rows)
    phrase = float(np.mean(phrase_costs)) if phrase_costs else 1.35
    peak = float(np.quantile(phrase_costs, .9)) if phrase_costs else 1.35
    seam = route['mean_join_cost']
    supplied_join = None
    if isinstance(supplied, dict) and supplied.get('mean_join_cost') is not None:
        supplied_join = float(supplied['mean_join_cost'])
        seam = max(seam, supplied_join)
    phrase_score = 100. * (1. - min(1., phrase / .95))
    peak_score = 100. * (1. - min(1., peak / 1.35))
    seam_score = 100. * (1. - min(1., seam / 2.25))
    score = .58 * phrase_score + .24 * peak_score + .18 * seam_score
    return dict(
        score=round(_clip(score), 2),
        phrases=len(rows),
        mean_phrase_cost=round(phrase, 6),
        p90_phrase_cost=round(peak, 6),
        mean_seam_cost=round(seam, 6),
        highest_cost_joins=route['highest_cost_joins'],
        maximum_join_cost=route['maximum_join_cost'],
        supplied_mean_join_cost=supplied_join,
    )


def _motif_signature(row, *, canonical_each=False):
    """Keep historical training signatures unless the chart scorer opts in."""
    slots = []
    keys = []
    shapes = []
    for event in row['events']:
        offset = Fraction(event['beat']) - row['begin']
        slots.append(int((offset * 4) % 16))
        parsed = [parse_object(text, event['bpm']) for text in event['objects']]
        shapes.append(tuple(sorted(obj['kind'] for obj in parsed)))
        outer = [(obj['kind'], int(obj['text'][0]) - 1) for obj in parsed
                 if obj['kind'] in ('tap', 'hold', 'slide')]
        if outer:
            keys.append(tuple(outer))
    variants = []
    for mirror in (False, True):
        direction = -1 if mirror else 1
        for rotation in range(8):
            moved = []
            for group in keys:
                if canonical_each:
                    # Written order of an EACH is immaterial. Sort after
                    # mapping, keeping the Hold/Slide attached to its pad.
                    moved.append(tuple(sorted((kind, direction * (key - rotation) % 8)
                                              for kind, key in group)))
                else:
                    moved.append(tuple(direction * (key - rotation) % 8 for _, key in group))
            variants.append(tuple(moved))
    key_grammar = min(variants) if variants else ()
    return tuple(slots), key_grammar, tuple(shapes)


def _motif_score(cells):
    rows = _phrase_rows(cells, width=4)
    if not rows:
        return dict(score=0., phrases=0, reason='no phrases')
    motifs = [_motif_signature(row, canonical_each=True) for row in rows]
    counts = Counter(motifs)
    unique = len(counts)
    reuse = 1. - unique / len(motifs)
    runs = []
    run = 1
    for left, right in zip(motifs, motifs[1:]):
        run = run + 1 if left == right else 1
        runs.append(run)
    longest = max([run] + runs)
    adjacent_reuse = sum(left == right for left, right in zip(motifs, motifs[1:]))
    adjacent = adjacent_reuse / max(1, len(motifs) - 1)
    # Human charts use recognizable motifs but rarely tile one phrase forever.
    balance = 100. - 120. * abs(reuse - .38)
    long_run_penalty = max(0, longest - 3) * 8.
    sequence_penalty = max(0., .08 - adjacent) * 180.
    score = balance - long_run_penalty - sequence_penalty
    return dict(
        score=round(_clip(score), 2),
        phrases=len(motifs),
        signature_policy='unordered_each_with_outer_kind_v2',
        unit_beats=4,
        unique_motifs=unique,
        reuse_ratio=round(reuse, 4),
        adjacent_reuse_ratio=round(adjacent, 4),
        longest_identical_run=longest,
    )


def _rank(values):
    values = np.asarray(values, dtype=float)
    # Stable sorting still assigns tied sections different ranks in time
    # order, which makes flat audio look like a rising arrangement.
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - .5*(counts+1))[inverse]


def _beat_clock(cells):
    """Integrate the authored tempo, including partial cells and empty spans."""
    starts, beats, rates = [], [], []
    for cell in cells:
        rate = float(cell['bpm']) / 60
        if rates and rate == rates[-1]:
            continue
        starts.append(float(Fraction(cell['start'])))
        beats.append(float(Fraction(cell['beat'])))
        rates.append(rate)
    starts = np.asarray(starts)

    def at(seconds):
        i = max(0, int(np.searchsorted(starts, seconds, side='right'))-1)
        return beats[i] + (seconds-starts[i])*rates[i]

    return at


def _correlation(left, right):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if len(left) < 3 or np.ptp(left) < 1e-9 or np.ptp(right) < 1e-9:
        return None
    return float(np.corrcoef(_rank(left), _rank(right))[0, 1])


def _emotion_score(cells, audio=None, sections=None):
    if audio is None or not sections or not cells:
        return None
    audio = np.asarray(audio)
    if audio.ndim != 2 or audio.shape[1] < 78 or not len(audio):
        return None
    rate = SR / HOP
    beat_at = _beat_clock(cells)
    attack_times = np.array([float(Fraction(c['start'])) for c in cells if c['objects']])
    expected, actual, rows = [], [], []
    for section in sections:
        begin = max(0., float(section.get('start_seconds', 0.)))
        end = min(len(audio) / rate, float(section.get('end_seconds', 0.)))
        if not math.isfinite(begin + end) or end - begin < .75:
            continue
        left, right = round(begin * rate), round(end * rate)
        frames = audio[left:right]
        if not len(frames) or not np.isfinite(frames).all():
            continue
        lo, hi = np.searchsorted(attack_times, [begin, end])
        attacks = int(hi - lo)
        beats = beat_at(end) - beat_at(begin)
        if beats <= 0:
            continue
        actual.append(round(math.log1p(attacks / beats), 8))
        onset = float(np.quantile(np.maximum(frames[:, 76], 0), .75))
        energy = float(np.median(np.maximum(frames[:, 77], 0)))
        spectrum = frames[:, :64].mean(0)
        band = (
            float(spectrum[43:64].mean() - spectrum[:21].mean())
            if len(spectrum) >= 64 else 0.
        )
        expected.append([onset, energy, band])
        rows.append(dict(
            start_seconds=begin,
            end_seconds=end,
            label=section.get('label'),
            attacks=attacks,
            beats=round(beats, 5),
            mean_bpm=round(60*beats/(end-begin), 4),
            attacks_per_second=round(attacks/(end-begin), 5),
            attack_rate=round(attacks / beats, 5),
            onset=round(onset, 6),
            energy=round(energy, 6),
            band_tilt=round(band, 6),
        ))
    if len(rows) < 3:
        return None
    expected = np.asarray(expected)
    ranks = np.column_stack([_rank(expected[:, index]) for index in range(3)])
    expected_score = ranks @ np.asarray([.45, .35, .20])
    rho = _correlation(expected_score, actual)
    if rho is None:
        return None
    score = _clip(50. + 50. * rho)
    return dict(
        score=round(score, 2),
        sections=len(rows),
        rank_correlation=round(rho, 4),
        details=rows,
    )


def _style_score(style_sources):
    sources = [dict(item) for item in (style_sources or ())]
    if not sources:
        return None
    designers = [
        str(item.get('designer') or '').strip()
        for item in sources
    ]
    designers = [name for name in designers if name]
    designer_score = None
    if designers:
        counts = Counter(designers)
        dominance = max(counts.values()) / len(designers)
        switches = sum(left != right for left, right in zip(designers, designers[1:]))
        switch_ratio = switches / max(1, len(designers) - 1)
        designer_score = 100. * (.78 * dominance + .22 * (1. - switch_ratio))
    tempo = []
    for item in sources:
        source_bpm = float(item.get('source_bpm') or 0.)
        target_bpm = float(item.get('target_bpm') or 0.)
        if source_bpm <= 0 or target_bpm <= 0:
            continue
        distance = abs(math.log2(source_bpm / target_bpm))
        tempo.append(max(0., 1. - distance / math.log2(1.5)))
    tempo_score = 100. * float(np.mean(tempo)) if tempo else None
    known = [value for value in (designer_score, tempo_score) if value is not None]
    if not known:
        return None
    return dict(
        score=round(_clip(sum(known) / len(known)), 2),
        designer_score=None if designer_score is None else round(_clip(designer_score), 2),
        tempo_score=None if tempo_score is None else round(_clip(tempo_score), 2),
        designers=dict(Counter(designers)),
        sources=len(sources),
    )


def analyze(text=None, difficulty=5, *, cells=None, audio=None, sections=None,
            style_sources=None, hand_flow_report=None):
    if cells is None:
        if text is None:
            raise ValueError('text or cells is required')
        cells = parse_chart(text, difficulty)
    dimensions = {
        'pulse_hierarchy': _pulse_score(cells),
        'phrase_flow': _phrase_flow_score(cells),
        'hand_ergonomics': _hand_score(cells, hand_flow_report),
        'motif_grammar': _motif_score(cells),
        'emotional_contour': _emotion_score(cells, audio, sections),
        'charter_style': _style_score(style_sources),
    }
    weights = {
        'pulse_hierarchy': .18,
        'phrase_flow': .22,
        'hand_ergonomics': .28,
        'motif_grammar': .20,
        'emotional_contour': .08,
        'charter_style': .04,
    }
    available = {
        name: dimensions[name]['score']
        for name in dimensions if dimensions[name] is not None
    }
    # Missing evidence contributes a neutral 50 instead of being normalized
    # away. This prevents an unmeasured chart from scoring artificially high.
    total = sum(
        weights[name] * available.get(name, 50.)
        for name in weights
    )
    confidence = sum(weights[name] for name in available)
    return dict(
        schema='mct-human-likeness/1',
        score=round(_clip(total), 2),
        confidence=round(confidence, 4),
        weights=weights,
        dimensions=dimensions,
        limitations=[
            '这是可解释的启发式风险评分，不等同于人工试玩。',
            '缺失的音频段落、谱师或反事实证据按中性 50 分处理，不会自动加分。',
            '独立 MaiMuriDX 只检查物理合法性，不证明音乐性或手顺。',
        ],
    )


def quality_gate(report):
    """Hard minimums only for strongly mechanical or unplayable-looking charts."""
    dimensions = report.get('dimensions', {})
    thresholds = {
        'pulse_hierarchy': 35.,
        'phrase_flow': 32.,
        'hand_ergonomics': 35.,
        'motif_grammar': 28.,
    }
    reasons = []
    if float(report.get('score', 0.)) < 48.:
        reasons.append(f"human_likeness={float(report.get('score', 0.)):.2f}<48")
    for name, minimum in thresholds.items():
        dimension = dimensions.get(name)
        if dimension is not None and float(dimension['score']) < minimum:
            reasons.append(f'{name}={float(dimension["score"]):.2f}<{minimum:g}')
    emotion = dimensions.get('emotional_contour')
    if emotion is not None and float(emotion['score']) < 20.:
        reasons.append(f'emotional_contour={float(emotion["score"]):.2f}<20')
    return dict(passed=not reasons, score=report.get('score'), reasons=reasons)
