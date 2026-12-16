"""Use measured generation weaknesses to weight verified source windows."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


POLICY = 'maigo-score-feedback-source-weighting-v1'
HAND_ROUTE_SCORE_POLICY = 'maigo-source-score-hand-carry-v2'
DIMENSIONS = ('onset_alignment', 'hand_ergonomics', 'phrase_flow', 'motif_grammar')


def _score(value):
    if isinstance(value, dict):
        value = value.get('score')
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        return None
    return float(value) if math.isfinite(value) and 0 <= value <= 100 else None


def validate_feedback(feedback):
    if feedback is None:
        return dict(policy=POLICY, reports=[], medians={},
                    priorities={name: 1. for name in DIMENSIONS})
    if not isinstance(feedback, dict) or feedback.get('policy') != POLICY:
        raise ValueError('评分反馈版本不兼容')
    priorities = feedback.get('priorities', {})
    if set(priorities) != set(DIMENSIONS) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not .5 <= value <= 2.
            for value in priorities.values()):
        raise ValueError('评分反馈权重无效')
    return feedback


def _feedback_reports(root):
    """Look in generated/job and generated/group/job, without following aliases."""
    parents = [root]
    for _ in range(2):
        children = []
        for parent in parents:
            for folder in parent.glob('*'):
                try:
                    # resolve also detects Windows junctions on Python 3.11.
                    if folder.is_symlink() or not folder.is_dir() or folder.resolve(strict=True) != folder:
                        continue
                    children.append(folder)
                    path = folder / 'composition.json'
                    if not path.is_symlink() and path.is_file() and path.resolve(strict=True) == path:
                        yield path.stat().st_mtime_ns, path
                except (OSError, RuntimeError):
                    continue
        parents = children


def _local_publication(folder, root, held_out_audio):
    """Check all paths used by the receipt before verifying its hashes."""
    from generation_permits import verify_publication

    output = folder / 'maidata.txt'
    receipt = folder / 'publication-receipt.json'
    try:
        if any(p.is_symlink() or p.resolve(strict=True) != p for p in (output, receipt)):
            return False
        document = json.loads(receipt.read_bytes())
        if document['audio_sha256'] in held_out_audio:
            return False
        for name in ('audio', 'validation_report'):
            path = Path(document[name])
            if not path.is_relative_to(root) or path.resolve(strict=True) != path:
                return False
        return verify_publication(output)
    except (OSError, RuntimeError, KeyError, ValueError, TypeError, AttributeError):
        return False


def collect_generation_feedback(root, *, architecture=None, limit=32, held_out_audio=()):
    """Freeze facet deficits from recent published charts, bound to output bytes.

    The generated text supplies evaluation evidence only. Its notes never enter
    the supervised dataset. Total scores mix missing dimensions and playability
    caps, so only comparable measured facets participate.
    """
    root = Path(root).resolve()
    observations = defaultdict(list)
    receipts = []
    seen = set()
    for _, path in sorted(_feedback_reports(root), reverse=True):
        if len(receipts) >= limit:
            break
        try:
            raw = path.read_bytes()
            value = json.loads(raw)
        except (OSError, ValueError):
            continue
        if not isinstance(value, dict) or value.get('passed') is not True:
            continue
        model = value.get('transformer') or {}
        if not isinstance(model, dict) or (
                architecture is not None and model.get('architecture') != architecture):
            continue
        report = value.get('chart_score') or {}
        if not isinstance(report, dict) or report.get('schema') != 'mct-chart-score/2-human-calibrated':
            continue
        output = path.parent / 'maidata.txt'
        if not _local_publication(path.parent, root, held_out_audio):
            continue
        measured = report.get('dimensions') or {}
        if not isinstance(measured, dict):
            continue
        human_report = measured.get('human_likeness') or {}
        human = human_report.get('dimensions', {}) if isinstance(human_report, dict) else {}
        if not isinstance(human, dict):
            human = {}
        facets = {name: _score(measured.get(name) if name == 'onset_alignment'
                               else human.get(name)) for name in DIMENSIONS}
        facets = {name: score for name, score in facets.items() if score is not None}
        if not facets:
            continue
        try:
            output_digest = hashlib.sha256(output.read_bytes()).hexdigest()
        except OSError:
            continue
        # Preview copies must not increase confidence or consume the limit.
        if output_digest in seen:
            continue
        seen.add(output_digest)
        for name, score in facets.items():
            observations[name].append(score)
        receipts.append(dict(composition=str(path.relative_to(root)),
                             composition_sha256=hashlib.sha256(raw).hexdigest(),
                             output_sha256=output_digest, facets=facets))
    medians = {name: float(np.median(values)) for name, values in observations.items()}
    deficits = {name: 1. - medians.get(name, 100.) / 100. for name in DIMENSIONS}
    center = sum(deficits.values()) / len(DIMENSIONS)
    # A single sample is useful feedback, with less influence than a repeated
    # weakness across several complete exports.
    confidence = min(1., len(receipts) / 8)
    priorities = {name: float(np.clip(1. + confidence * (deficits[name] - center), .5, 2.))
                  for name in DIMENSIONS}
    return dict(policy=POLICY, architecture=architecture, reports=receipts,
                medians=medians, priorities=priorities)


class SourceScoreIndex:
    """Precompute score blocks once; query all cached windows without rescans."""
    def __init__(self, cells, onset_times, *, legacy_hand_flow=False):
        from hand_flow import HandFlow
        from human_likeness import _motif_signature
        from mct_v4_core import phrase_events

        active = [cell for cell in cells if cell['objects']]
        self.attack_times = np.asarray([float(Fraction(c['start'])) for c in active])
        self.onset_prefix = None
        if onset_times:
            onsets = np.asarray(onset_times)
            insertion = np.searchsorted(onsets, self.attack_times).clip(0, len(onsets) - 1)
            previous = np.maximum(insertion - 1, 0)
            distance = np.minimum(abs(onsets[insertion] - self.attack_times),
                                  abs(onsets[previous] - self.attack_times))
            self.onset_prefix = np.r_[0, np.cumsum(distance <= .07)]
        self.blocks = []
        self.motifs = []
        flow = HandFlow(legacy=legacy_hand_flow)
        route_segments = []
        route_rows = []
        for width in (8, 4):
            groups = defaultdict(list)
            for cell in active:
                groups[int(Fraction(cell['beat']) // width) * width].append(cell)
            for number, (begin, group) in enumerate(sorted(groups.items())):
                row = dict(id=f'phrase-{begin}', begin=Fraction(begin),
                           events=phrase_events(group, begin, begin + width))
                segment = dict(
                    start_seconds=float(Fraction(group[0]['start'])),
                    end_seconds=float(Fraction(group[-1]['end'])),
                    bpm=float(group[0]['bpm']),
                    source_events=[dict(start=c['start'], bpm=float(c['bpm'])) for c in group])
                if width == 4:
                    self.motifs.append((segment['start_seconds'], segment['end_seconds'],
                                        _motif_signature(row)))
                    continue
                counts = np.zeros(4)
                for cell in group:
                    counts[min(3, int((Fraction(cell['beat']) - begin) // 2))] += 1
                rough = float(abs(np.diff(counts)).mean() / (counts.mean() + .25))
                cost = float(flow.phrase(number, segment, row)[1])
                route_segments.append(segment)
                route_rows.append(row)
                self.blocks.append((segment['start_seconds'], segment['end_seconds'],
                                    cost, 0., rough, float(counts[0] == 0), float(counts.mean())))
        self.blocks = np.asarray(self.blocks, dtype=float).reshape(-1, 7)
        for index, seam in flow.path_joins(route_segments, route_rows):
            self.blocks[index, 3] = seam
        self.block_starts = self.blocks[:, 0]
        self.block_ends = self.blocks[:, 1]
        self.motif_starts = np.asarray([m[0] for m in self.motifs])
        self.motif_ends = np.asarray([m[1] for m in self.motifs])

    def window(self, start, end):
        first, stop = np.searchsorted(self.attack_times, [start, end])
        if first == stop:
            return {}
        result = {}
        if self.onset_prefix is not None:
            result['onset_alignment'] = float(
                100 * (self.onset_prefix[stop] - self.onset_prefix[first]) / (stop - first))
        # Include the immediate join without rescoring the chart outside the
        # window. Cost blocks and canonical motifs were measured only once.
        lo = np.searchsorted(self.block_ends, start - .65, side='right')
        hi = np.searchsorted(self.block_starts, end + .65, side='left')
        blocks = self.blocks[lo:hi]
        if len(blocks):
            duration = np.maximum(0., np.minimum(blocks[:, 1], end + .65) -
                                  np.maximum(blocks[:, 0], start - .65))
            weight = duration / max(float(duration.sum()), 1e-6)
            phrase = float(blocks[:, 2] @ weight)
            peak = float(np.quantile(blocks[:, 2], .9))
            seam = float(blocks[:, 3].mean()) if len(blocks) > 1 else 0.
            hand = (.58 * (1 - min(1., phrase / .95)) +
                    .24 * (1 - min(1., peak / 1.35)) +
                    .18 * (1 - min(1., seam / 2.25)))
            result['hand_ergonomics'] = float(np.clip(100 * hand, 0, 100))
            abrupt = (np.abs(np.diff(blocks[:, 6])) /
                      (blocks[:-1, 6] + blocks[1:, 6] + .5) > .72)
            flow = (100 - 48 * min(1., float(blocks[:, 4] @ weight) / 1.25)
                    - 24 * (float(abrupt.mean()) if len(abrupt) else 0)
                    - 12 * float(blocks[:, 5] @ weight))
            result['phrase_flow'] = float(np.clip(flow, 0, 100))
        lo = np.searchsorted(self.motif_ends, start, side='right')
        hi = np.searchsorted(self.motif_starts, end, side='left')
        motifs = [entry[2] for entry in self.motifs[lo:hi]]
        if motifs:
            reuse = 1 - len(set(motifs)) / len(motifs)
            pairs = list(zip(motifs, motifs[1:]))
            adjacent = sum(a == b for a, b in pairs) / max(1, len(pairs))
            longest = run = 1
            for a, b in pairs:
                run = run + 1 if a == b else 1
                longest = max(longest, run)
            motif = (100 - 120 * abs(reuse - .38) - max(0, longest - 3) * 8
                     - max(0., .08 - adjacent) * 180)
            result['motif_grammar'] = float(np.clip(motif, 0, 100))
        return result


def source_window_scores(cells, onset_times, start, end):
    return SourceScoreIndex(cells, onset_times).window(start, end)


def apply_window_weights(records, feedback=None):
    """Keep all windows and compare scores within type, level and tempo cohorts."""
    feedback = validate_feedback(feedback)
    cohorts = defaultdict(list)
    indexed = []
    for row in records:
        # Nearby tempos and half-level bands keep hard/fast sources from being
        # downweighted merely because they require more movement.
        band = (row['chart_type'], row['difficulty'], math.floor(row['level'] * 2),
                round(6 * math.log2(max(float(row['bpm']), 1.) / 120)))
        cohorts[band].append(row)
        indexed.append((row, band))

    def statistics(rows):
        result = {}
        for name in DIMENSIONS:
            values = [row['source_scores'][name] for row in rows
                      if name in row.get('source_scores', {})]
            if len(values) >= 4:
                lower, center, upper = np.quantile(values, [.25, .5, .75])
                result[name] = float(center), max(10., float(upper - lower))
        return result

    summaries = {band: statistics(rows) for band, rows in cohorts.items() if len(rows) >= 4}
    for row, band in indexed:
        # A rare tempo/level keeps its authored target and neutral weight
        # rather than borrowing a mismatched easier/slower comparison.
        summary = summaries.get(band, {})
        evidence, mass = 0., 0.
        for name, score in row.get('source_scores', {}).items():
            if name not in summary:
                continue
            center, units = summary[name]
            priority = feedback['priorities'][name]
            evidence += priority * float(np.clip((score - center) / units, -2, 2))
            mass += priority
        row['score_weight'] = float(np.clip(1. + .10 * evidence / mass, .8, 1.2)) if mass else 1.
    weights = [row['score_weight'] for row in records]
    return dict(policy=POLICY, windows=len(records), scored_windows=sum(bool(r.get('source_scores')) for r in records),
                weight_mean=float(np.mean(weights)) if weights else 1.,
                weight_min=min(weights, default=1.), weight_max=max(weights, default=1.),
                feedback=feedback,
                dimension_means={name: float(np.mean(values)) for name in DIMENSIONS
                                 if (values := [r['source_scores'][name] for r in records
                                                if name in r.get('source_scores', {})])})


def annotate_source_windows(records, cache, feedback=None, *, score_cache=None, progress=None,
                            legacy_hand_flow=False):
    """Score each immutable chart once, with audio evidence shared by song."""
    from chart_schema_v2 import read_text
    from chart_schema_v3 import parse_chart
    from dataset_v2 import HOP, SR
    from rhythm_evidence import onset_evidence, onset_times

    cache = Path(cache)
    grouped = defaultdict(list)
    for row in records:
        grouped[row['chart'], row['difficulty']].append(row)
    audio_onsets = {}
    score_policy = POLICY if legacy_hand_flow else HAND_ROUTE_SCORE_POLICY
    score_cache = Path(score_cache) if score_cache is not None else None
    if score_cache is not None:
        score_cache.mkdir(parents=True, exist_ok=True)
    hits = 0
    for number, ((chart, difficulty), rows) in enumerate(grouped.items(), 1):
        path = Path(chart)
        text = read_text(path)
        signature = hashlib.sha256((str(path.resolve()) + str(difficulty) + text).encode('utf-8')).hexdigest()
        if any(Path(row['plan_file']).name.split('.', 1)[0] != signature for row in rows):
            raise ValueError('原谱已改变，无法核对训练评分：' + chart)
        identity = rows[0]['audio_sha256']
        fingerprint = hashlib.sha256((score_policy + signature + identity).encode()).hexdigest()
        cached = score_cache / (fingerprint + '.json') if score_cache is not None else None
        scores = {}
        if cached is not None and cached.is_file():
            try:
                saved = json.loads(cached.read_text(encoding='utf-8'))
                candidate = saved.get('scores', {}) if isinstance(saved, dict) else {}
                valid = isinstance(candidate, dict) and all(
                    isinstance(value, dict) and set(value) <= set(DIMENSIONS)
                    and all(_score(score) is not None for score in value.values())
                    for value in candidate.values())
                if (valid and saved.get('policy') == score_policy and
                        saved.get('source_sha256') == signature):
                    scores = candidate
            except (OSError, ValueError):
                pass
        keys = [row['start'] + ':' + row['end'] for row in rows]
        if scores and all(key in scores for key in keys):
            for row, key in zip(rows, keys):
                row['source_scores'] = scores[key]
            hits += 1
            if progress:
                progress(number, len(grouped))
            continue
        cells = parse_chart(text, difficulty)
        if identity not in audio_onsets:
            audio = np.load(cache / rows[0]['audio_file'], mmap_mode='r', allow_pickle=False)
            audio_onsets[identity] = onset_times(onset_evidence(audio, SR / HOP), SR / HOP)
        index = SourceScoreIndex(cells, audio_onsets[identity], legacy_hand_flow=legacy_hand_flow)
        for row, key in zip(rows, keys):
            row['source_scores'] = index.window(float(Fraction(row['start'])), float(Fraction(row['end'])))
            scores[key] = row['source_scores']
        if cached is not None:
            from mct_v4_core import atomic_json
            atomic_json(cached, dict(policy=score_policy, source_sha256=signature, scores=scores))
        if progress:
            progress(number, len(grouped))
    result = apply_window_weights(records, feedback)
    result['source_score_policy'] = score_policy
    result['charts'] = len(grouped)
    result['cache_hits'] = hits
    return result
