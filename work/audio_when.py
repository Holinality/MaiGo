"""Freeze an audio-derived WHEN plan before configuration retrieval."""
import math
import hashlib
import json
from fractions import Fraction
from functools import lru_cache

import numpy as np

from chart_schema_v3 import parse_object
from mct_v4_core import HOP, SR, object_tail, render_chart


def select_positions(onset, start, seconds_per_beat, width, count, resting=False):
    """Score eighth notes first and use sixteenths when the budget needs them."""
    half_beats = [Fraction(tick, 2) for tick in range(16) if tick / 2 < width - 1e-7]
    grid = (half_beats if count <= len(half_beats) else
            [Fraction(tick, 4) for tick in range(32) if tick / 4 < width - 1e-7])
    if count <= 0 or not grid:
        return ()
    count = min(len(grid), count)
    scores = []
    for beat in grid:
        seconds = start + float(beat) * seconds_per_beat
        low = max(0, round((seconds - .045) * SR / HOP))
        high = min(len(onset), round((seconds + .055) * SR / HOP))
        evidence = float(np.max(onset[low:high])) if high > low else 0.
        scores.append(evidence + (.24 if beat.denominator == 1 else .17 if beat.denominator == 2 else 0.))

    # Reserve one strong position per whole beat in a sustained passage.
    # In recovery, use two-beat groups and let the smaller budget leave space.
    group_width = 2 if resting else 1
    groups = {}
    for index, beat in enumerate(grid):
        groups.setdefault(int(beat) // group_width, []).append(index)
    winners = [max(indices, key=lambda i: (scores[i], -i)) for indices in groups.values()]
    chosen = set(sorted(winners, key=lambda i: (-scores[i], i))[:count])
    while len(chosen) < count:
        def rank(index):
            distance = min(abs(i-index) for i in chosen)
            return scores[index] + .16 * min(distance, 4), -index
        chosen.add(max((i for i in range(len(grid)) if i not in chosen), key=rank))
    return tuple(grid[i] for i in sorted(chosen))


def freeze(audio, segments, workload_plan, available_counts, offset, bpm, recovery):
    if any(not (math.isfinite(a) and math.isfinite(b) and 0 <= a < b) for a,b in recovery):
        raise ValueError('休息提示需要有效的音频起止秒数')
    if len(segments) != len(workload_plan['phrases']):
        raise ValueError('WHEN 与负荷规划的段数不一致')
    onset = audio[:, 76]
    seconds_per_beat = 60 / bpm
    phrases = []
    absolute = []
    for segment, quota in zip(segments, workload_plan['phrases']):
        start, end = segment['start_seconds'], segment['end_seconds']
        width = max(0., (min(end, segment.get('note_end_seconds', end)) - start) / seconds_per_beat)
        marked = any(min(end,b) - max(start,a) >= (end-start)/2 - 1e-7 for a,b in recovery)
        resting = marked or quota['role'] == 'recovery' or segment.get('semantic_label') == 'break'
        if segment.get('silence'):
            requested = 0
        elif marked:
            requested = max(1, round(width * .625))
        else:
            requested = max(1, quota['attacks'])
            if not resting and width >= 7.99:
                requested = max(8, requested)
        count = 0
        if requested:
            capacity = len([i for i in range(32) if i / 4 < width - 1e-7])
            limit = min(capacity, 18 if not resting else max(1,requested))
            counts = [n for n in available_counts if 0 < n <= limit]
            if not counts:
                raise ValueError(f'{start:.3f} 秒没有对应采音数的完整配置')
            count = min(counts,key=lambda n:(abs(n-requested),n))
        positions = select_positions(onset, start, seconds_per_beat, width, count, resting)
        segment['when_beats'] = tuple(map(str,positions))
        absolute.extend(Fraction(segment['begin_beat']) + p for p in positions)
        phrases.append(dict(start=start,end=end,role='silence' if segment.get('silence') else
                            'marked_recovery' if marked else 'recovery' if resting else 'body',
                            requested=requested,local_beats=list(segment['when_beats'])))
    if not absolute or any(a >= b for a,b in zip(absolute,absolute[1:])):
        raise ValueError('WHEN 计划为空或采音顺序有误')
    timing = [str(Fraction(str(offset))+p*60/Fraction(str(bpm))) for p in absolute]
    return dict(schema='mct-audio-when/1',selection='audio onset + workload budgets',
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
            match=next(((delta,row) for (delta,_,row),report in zip(batch,checker.check_many(requests))
                        if report['passed']),None)
            if match:
                delta,row=match
                path[index]=row
                total+=delta
                break
        if total>=required:
            return (0.,path,None,None)
    return None
