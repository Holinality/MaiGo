"""Freeze an audio-derived WHEN plan before configuration retrieval."""
import math
import hashlib
import json
from fractions import Fraction
from functools import lru_cache

import numpy as np

from chart_schema_v3 import parse_object
from mct_v4_core import HOP, SR, audio_grid_supported, object_tail, render_chart
from rhythm_evidence import grid_evidence, onset_evidence, onset_peaks, quiet_frames


_GRID = tuple(sorted({Fraction(tick, division) for division in (2, 3, 4, 6)
                      for tick in range(8 * division)}))
# Third/sixth phases need enough acoustic evidence to distinguish them from
# the delayed envelope of a straight rhythm. Real triplet runs remain legal.
_SUBDIVISION_COST = {1: 0., 2: .025, 3: .22, 4: .075, 6: .27}


def select_positions(onset, start, seconds_per_beat, width, count, resting=False, *,
                     gap_from_previous=None, quiet=None, not_before=None):
    """Choose one coherent envelope rise time for the whole phrase."""
    grid = _position_grid(start, seconds_per_beat, width)
    if not_before is not None:
        grid = tuple(b for b in grid if start + float(b)*seconds_per_beat >= not_before-1e-8)
    if count <= 0 or len(grid) < count:
        return ()
    links = _position_links(grid, bool(resting))
    candidates = [
        _select_positions(onset, start, seconds_per_beat, width, count, resting,
                          gap_from_previous, quiet, rise_time, grid=grid, links=links)
        for rise_time in (0., .012, .024, .036)
    ]
    valid = [candidate for candidate in candidates if candidate is not None]
    return max(valid, key=lambda candidate: candidate[0])[1] if valid else ()


def _position_grid(start, seconds_per_beat, width):
    return tuple(beat for beat in _GRID if float(beat) < width - 1e-7
                 and start + float(beat) * seconds_per_beat >= -1e-8)


@lru_cache(maxsize=256)
def _position_links(grid, resting):
    """Cache only exporter legality; acoustic weights vary with the rise time."""
    group_width = 2 if resting else 1
    groups = [int(beat) // group_width for beat in grid]
    return tuple(tuple((i, .14 if groups[i] != groups[j] else 0.,
                        beat - grid[i] < Fraction(1, 2))
                       for i in range(j) if audio_grid_supported(beat - grid[i]))
                 for j, beat in enumerate(grid))


def _select_positions(onset, start, seconds_per_beat, width, count, resting,
                      gap_from_previous, quiet, rise_time, *, grid=None, links=None):
    """Mix subdivisions only where the exporter can represent their exact gaps."""
    if grid is None:
        grid = _position_grid(start, seconds_per_beat, width)
    if count <= 0 or len(grid) < count:
        return None
    if links is None:
        links = _position_links(grid, bool(resting))
    scores, supports = [], []
    for beat in grid:
        seconds = start + float(beat) * seconds_per_beat
        # Adjacent closed or triplet slots share the same acoustic tolerance.
        # Do not let a coarse subdivision win solely by using a wider window.
        # Each hypothesis uses one delay for every slot. Giving each candidate
        # its own delay can invent triplets around a steady but slow attack.
        evidence = grid_evidence(onset, seconds + rise_time, SR / HOP, seconds_per_beat / 6)
        supports.append(evidence)
        frame = round(seconds * SR / HOP)
        rest_penalty = 1.25 if quiet is not None and 0 <= frame < len(quiet) and quiet[frame] else 0.
        scores.append(1.35 * evidence - _SUBDIVISION_COST[beat.denominator] - rest_penalty)

    # Consecutive points must be representable by the exporter, even when
    # both points fall individually on a valid triplet grid.
    spread_bonus = .14
    # Do not cache this penalty: supports depend on onset data and rise_time.
    weighted_links = tuple(tuple((i, bonus -
        (.55 * max(0., .36 - min(supports[i], supports[j])) if short_gap else 0.))
        for i, bonus, short_gap in incoming) for j, incoming in enumerate(links))
    paths = {}
    for j, beat in enumerate(grid):
        gap = beat if gap_from_previous is None else gap_from_previous + beat
        if (gap_from_previous is None and beat == 0) or audio_grid_supported(gap):
            paths[j] = (scores[j] + spread_bonus, (j,))
    for _ in range(1, count):
        next_paths = {}
        for j, incoming in enumerate(weighted_links):
            best = max(((paths[i][0] + bonus, paths[i][1]) for i, bonus in incoming if i in paths),
                       key=lambda item: item[0], default=None)
            if best is not None:
                next_paths[j] = (best[0] + scores[j], best[1] + (j,))
        paths = next_paths
        if not paths:
            return None
    if not paths:
        return None
    score, chosen = max(paths.values(), key=lambda item: item[0])
    return score - .03 * count * rise_time / .036, tuple(grid[i] for i in chosen)


def freeze(audio, segments, workload_plan, available_counts, offset, bpm, recovery, *, evidence=None,max_attacks=18):
    if any(not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b) for a,b in recovery):
        raise ValueError('休息提示需要有效的音频起止秒数')
    if len(segments) != len(workload_plan['phrases']):
        raise ValueError('WHEN 与负荷规划的段数不一致')
    onset = evidence if evidence is not None else onset_evidence(audio, SR / HOP)
    quiet = quiet_frames(audio, onset, SR / HOP)
    seconds_per_beat = 60 / bpm
    phrases = []
    absolute = []
    for segment, quota in zip(segments, workload_plan['phrases']):
        start, end = segment['start_seconds'], segment['end_seconds']
        width = max(0., (min(end, segment.get('note_end_seconds', end)) - start) / seconds_per_beat)
        first = segment.get('note_start_seconds', start)
        audible = max(0., width - (first - start) / seconds_per_beat)
        partial = first > start or ('audio_end_beat' in segment and width < 8-1e-7)
        marked = any(min(end,b) - max(start,a) >= (end-start)/2 - 1e-7 for a,b in recovery)
        resting = marked or quota['role'] == 'recovery' or segment.get('semantic_label') == 'break'
        left = max(0, math.ceil(first * SR / HOP))
        right = min(len(quiet), math.ceil((start + width * seconds_per_beat) * SR / HOP))
        if segment.get('silence') or (right > left and quiet[left:right].all()):
            segment['silence'] = True
            requested = 0
        elif marked:
            requested = max(1, round(audible * .625))
        else:
            requested = max(1, quota['attacks'])
            # The workload is the upper-level intent. Resist filling it with
            # phantom grid cells when this measure has few audible attacks.
            supported = len(onset_peaks(onset[left:right], SR / HOP)) if right > left else 0
            requested = min(requested, max(math.ceil(requested * .72), supported + 2))
        count = 0
        if requested:
            capacity = math.ceil(max(0., audible - 1e-7) * 6)
            if partial:
                capacity = min(capacity, math.ceil(audible * max_attacks / 8))
            limit = min(capacity, max_attacks if not resting else max(1,requested))
            counts = [n for n in available_counts if 0 < n <= limit]
            if not counts and not partial:
                raise ValueError(f'{start:.3f} 秒没有对应采音数的完整配置')
        begin = Fraction(segment['begin_beat'])
        gap = begin - absolute[-1] if absolute else None
        positions = ()
        if requested:
            for count in sorted(counts, key=lambda n: (abs(n-requested), n)):
                positions = select_positions(onset, start, seconds_per_beat, width, count, resting,
                                             gap_from_previous=gap, quiet=quiet, not_before=first)
                if positions:
                    break
            if not positions and partial:
                segment.update(silence=True, edge_rest_reason='no_complete_when')
                requested = 0
            elif not positions:
                raise ValueError(f'{start:.3f} 秒没有能接续上一段且满足允许拍分的出音数量')
        segment['when_beats'] = tuple(map(str,positions))
        absolute.extend(begin + p for p in positions)
        phrases.append(dict(start=start,end=end,role='silence' if segment.get('silence') else
                            'marked_recovery' if marked else 'recovery' if resting else 'body',
                            requested=requested,local_beats=list(segment['when_beats'])))
    if not absolute or any(a >= b for a,b in zip(absolute,absolute[1:])):
        raise ValueError('WHEN 计划为空或采音顺序有误')
    timing = [str(Fraction(str(offset))+p*60/Fraction(str(bpm))) for p in absolute]
    return dict(schema='mct-audio-when/1',selection='distinct acoustic peaks + phrase-coherent rise time + compatible subdivisions + rest-aware workload budgets',
                phrases=phrases,recovery_hints=recovery,event_times=timing)


def map_phrase(row, beats):
    """Map complete EACH groups one-to-one, preserving object tokens."""
    events = row['events']
    if len(events) != len(beats) or any(not e['objects'] for e in events):
        raise ValueError('配置无法逐点实现锁定的 WHEN')
    return dict(row,events=[dict(e,beat=str(b)) for e,b in zip(events,beats)])


def import_studio_when(path, audio_path, segments, offset, bpm, difficulty, level, duration):
    """Bind Studio's audio-derived anchors to MCT's Audio job and phrase grid."""
    raw = path.read_bytes()
    doc = json.loads(raw)
    with audio_path.open('rb') as stream:
        audio_hash = hashlib.file_digest(stream, 'sha256').hexdigest()
    if (doc.get('schema') != 'mct-studio-when/1' or doc.get('audio_sha256') != audio_hash
            or doc.get('slot') != difficulty or doc.get('level') != level
            or Fraction(str(doc['offset'])) != Fraction(str(offset)) or doc.get('bpm') != bpm):
        raise ValueError('Studio WHEN 的音频、偏移、BPM 或难度与本任务不一致')
    ticks = doc['anchor_ticks']
    if (not ticks or doc['ticks_per_beat'] != 96 or
            any(type(tick) is not int or tick < 0 for tick in ticks) or
            any(a >= b for a,b in zip(ticks,ticks[1:]))):
        raise ValueError('Studio WHEN 采音 tick 无效')
    times = [Fraction(str(offset)) + Fraction(tick,96)*60/Fraction(str(bpm)) for tick in ticks]
    if times != [Fraction(t) for t in doc['event_times']] or times[-1] >= Fraction(str(duration)):
        raise ValueError('Studio WHEN 秒数与 tick 不符，或有采音超过音频边界')
    phrases = []
    reconstructed = []
    for segment in segments:
        begin = Fraction(segment['begin_beat'])
        beats = [Fraction(tick,96)-begin for tick in ticks if begin <= Fraction(tick,96) < begin+8]
        segment['when_beats'] = tuple(map(str,beats))
        segment['silence'] = not beats
        if beats:
            # In this mode Studio is the authority on the last audible note.
            segment.pop('note_end_seconds',None)
        reconstructed.extend(begin+beat for beat in beats)
        phrases.append(dict(start=segment['start_seconds'],end=segment['end_seconds'],
                            role='studio_when' if beats else 'silence',requested=len(beats),
                            local_beats=list(segment['when_beats'])))
    if reconstructed != [Fraction(tick,96) for tick in ticks]:
        raise ValueError('MCT 分段无法覆盖完整 Studio WHEN')
    return dict(schema='mct-audio-when/1',selection='Studio native WHEN',
                source_path=str(path.resolve()),source_sha256=hashlib.sha256(raw).hexdigest(),
                phrases=phrases,recovery_hints=[],event_times=list(map(str,times)))


@lru_cache(maxsize=65536)
def note_span(token, bpm):
    return object_tail(parse_object(token, bpm), bpm)


def mapped_end(row, beats):
    """Compute occupation on the target timeline without reparsing every row."""
    return max(Fraction(beat) + note_span(token, event['bpm'])
               for event,beat in zip(row['events'], beats) for token in event['objects'])


def restore_slide_budget(states, choices, segments, composer, required, slide_count, checker, phase):
    """Reopen one whole phrase at a time on the fixed timeline.

    The short check rejects unplayable joins cheaply. The original whole-chart
    gate remains the authority after these replacements.
    """
    path = list(max(states,key=lambda s:(sum(slide_count(row) for row in s[1]),-s[0]))[1])
    total = sum(map(slide_count,path))
    if total >= required:
        return None
    hand_flow=getattr(composer,'hand_flow',None)
    alternatives = {}
    for index,items in choices.items():
        current = slide_count(path[index])
        ranked = [(slide_count(row)-current,score,row) for score,row in items
                  if slide_count(row)>current]
        if ranked:
            alternatives[index] = sorted(ranked,key=lambda r:(-r[0],r[1]))[:48]
    order = sorted(alternatives,key=lambda index:-alternatives[index][0][0])
    for index in order:
        low,high = max(0,index-2), min(len(segments),index+3)
        origin = Fraction(segments[low]['begin_beat'])
        bpm = segments[index]['bpm']
        start = float((phase+origin*60/Fraction(str(bpm))) % 1)
        end_beat = (high-low)*8
        for begin in range(0,len(alternatives[index]),12):
            batch=alternatives[index][begin:begin+12]
            requests=[]
            for _,_,trial in batch:
                events=[]
                for slot in range(low,high):
                    row = trial if slot==index else path[slot]
                    if row:
                        base = Fraction(segments[slot]['begin_beat'])-origin
                        events.extend(dict(event,beat=str(base+Fraction(event['beat']))) for event in row['events'])
                text = render_chart(events,bpm,start,composer.difficulty,composer.level,'Locked WHEN',
                                    end_beat=end_beat,preferred_tail_grid=True)
                requests.append((text,'prefix',start+end_beat*60/bpm-2))
            passed=[(delta,row) for (delta,_,row),report in zip(batch,checker.check_many(requests))
                    if report['passed']]
            if passed:
                delta,row=passed[0]
                peers=[candidate for gain,candidate in passed if gain==delta]
                if hand_flow is not None and len(peers)>1:
                    row=min(peers,key=lambda candidate:hand_flow.replacement_cost(segments,path,index,candidate))
                path[index]=row
                total+=delta
                break
        if total>=required:
            return (0.,path,None,None)
    return None
