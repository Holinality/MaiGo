"""MCT 0.4.0: exact phrase representation and measurable composition features.

This module does not sample individual keys or flatten slides into taps. The
retrieval unit includes rhythm, EACH groups, full slide branches and durations.
Audio section labels are hypotheses, not ground-truth verse/chorus annotations.
"""
from __future__ import annotations

from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
from app_version import RELEASE_NAME, VERSION
from chart_schema_v3 import parse_chart, parse_object
from chart_schema_v2 import note_timing

SCHEMA = 'mct-phrase-context-0.4.0'
SR, HOP = 22050, 256
FIELDS = ('log_attacks_per_beat', 'log_objects_per_beat', 'slide_share',
          'hold_share', 'touch_share', 'each_share', 'branch_share',
          'chain_share', 'break_share', 'same_key_share', 'mean_motion',
          'ring_run_share', 'rhythm_entropy', 'key_entropy', 'tail_beats',
          'max_simultaneous')


def atomic_json(path, value):
    from v3_worker import atomic
    json.dumps(value, allow_nan=False)  # Validate before touching the destination.
    atomic(Path(path), value)


def object_tail(obj, bpm):
    """Lifetime in beats, including ONE initial wait for a chained slide."""
    if obj['kind'] in ('hold', 'touch_hold'):
        return note_timing(obj['text'], bpm, allow_zero=True)[1]
    if obj['kind'] != 'slide':
        return F(0)
    tails = []
    for branch in obj['branches']:
        timed = [s['timing'] for s in branch['segments'] if s['timing']]
        parts = [note_timing('[' + s + ']', bpm) for s in timed]
        tails.append(parts[0][0] + sum((p[1] for p in parts), F(0)))
    return max(tails)


def action_kind(obj, bpm):
    """Classify an action for planning while preserving its Simai spelling."""
    kind = obj['kind']
    if kind == 'hold' and object_tail(obj, bpm) == 0:
        return 'tap'
    return kind


@lru_cache(maxsize=32768,typed=True)
def adapt_object(text, source_bpm, target_bpm):
    """Preserve beat-relative waits/motion even for explicit-seconds syntax.

Duration rationals are exact; explicit wait seconds are written to 12 decimal
places (well below the checker's frame resolution). No geometry is changed.
"""
    obj = parse_object(text, source_bpm)
    hold = obj['kind'] in ('hold', 'touch_hold')
    def replace(match):
        wait, duration = note_timing(match[0], source_bpm, allow_zero=hold)
        ratio = f'{4 * duration.denominator}:{duration.numerator}'
        return '[' + ('' if hold or wait == 1 else f'{float(wait * 60 / F(str(target_bpm))):.12f}##') + ratio + ']'
    rendered = re.sub(r'\[[^\]]+\]', replace, obj['text'])
    parse_object(rendered, target_bpm)
    return rendered


def phrase_events(cells, begin, end):
    begin, end = F(begin), F(end)
    return [{'beat': str(F(c['beat']) - begin), 'bpm': c['bpm'],
             'objects': [o['text'] for o in c['objects']]} for c in cells
            if begin <= F(c['beat']) < end and c['objects']]


def occupied_end(events):
    """Last occupied beat, including Hold releases and complete Slide tails."""
    end = F(0)
    for event in events:
        beat = F(event['beat'])
        for text in event['objects']:
            obj = parse_object(text, event['bpm'])
            end = max(end, beat + object_tail(obj, event['bpm']))
    return end


ALLOWED_AUDIO_DIVISIONS=frozenset((1,2,4,8,12,16,24))


def audio_grid_supported(gap):
    """Return whether an attack gap is renderable without 32/48/96 grids."""
    gap=F(gap)
    if gap<=0:return False
    divisor=math.gcd(4*gap.denominator,gap.numerator)
    return 4*gap.denominator//divisor in ALLOWED_AUDIO_DIVISIONS


def audio_row_grid_supported(row):
    beats=[F(event['beat']) for event in row['events']]
    return bool(beats) and all(b>=0 and (b==0 or audio_grid_supported(b)) for b in beats) and all(
        audio_grid_supported(right-left) for left,right in zip(beats,beats[1:]))


def audio_chart_grid_supported(events,end_beat):
    times=sorted({F(event['beat']) for event in events})
    if not times or times[0]<0 or times[-1]>=F(end_beat):return False
    # The chart terminator is not an attack. Silence from the last note to
    # the end need not itself be a preferred subdivision.
    points=([F(0)] if times[0]>0 else [])+times
    return all(audio_grid_supported(right-left) for left,right in zip(points,points[1:]))


def last_active_audio_seconds(audio,bpm):
    """Conservative last rhythmic onset, ignoring a silent/reverb-only tail."""
    if not len(audio):return 0.
    onset=np.asarray(audio[:,76],np.float32)
    rms=np.asarray(audio[:,77],np.float32)
    onset_floor=max(.06,float(np.quantile(onset,.9))*.2)
    rms_floor=max(.03,float(np.quantile(rms,.5))*.15)
    active=np.flatnonzero((onset>=onset_floor)&(rms>=rms_floor))
    if not len(active):return 0.
    return min(len(audio)*HOP/SR,(float(active[-1])*HOP/SR)+max(.18,30/max(1.,bpm)))


def entropy(values):
    counts = np.array(list(Counter(values).values()), dtype=float)
    if len(counts) < 2:
        return 0.0
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


def metrics(events, beats):
    kinds, keys, intervals, motions = [], [], [], []
    slides = holds = touches = each = branches = chains = breaks = repeats = 0
    previous = None
    run = longest = 1
    direction = 0
    ring_transitions = 0
    end = F(0)
    max_each = 0
    previous_beat = None
    for event in events:
        beat = F(event['beat'])
        objects = [parse_object(t, event['bpm']) for t in event['objects']]
        max_each = max(max_each, len(objects))
        each += len(objects) > 1
        if previous_beat is not None:
            intervals.append(str(beat - previous_beat))
        previous_beat = beat
        for obj in objects:
            kind = action_kind(obj, event['bpm']); kinds.append(kind)
            slides += kind == 'slide'
            holds += kind in ('hold', 'touch_hold')
            touches += kind in ('touch', 'touch_hold')
            branches += kind == 'slide' and len(obj['branches']) > 1
            chains += kind == 'slide' and any(len(b['segments']) > 1 for b in obj['branches'])
            breaks += 'b' in obj['text']
            end = max(end, beat + object_tail(obj, event['bpm']))
        outer = [int(o['text'][0]) for o in objects if o['kind'] in ('tap', 'hold', 'slide')]
        keys.extend(outer)
        # Only contiguous SINGLE outer attacks count as a mechanical ring run.
        # Touch/EACH interrupts it. Brief legitimate circles are not forbidden.
        current = outer[0] if len(objects) == 1 and len(outer) == 1 else None
        if current is not None and previous is not None:
            delta = (current - previous) % 8
            repeats += delta == 0
            motions.append(min(delta, 8 - delta) / 4)
            new_direction = 1 if delta == 1 else -1 if delta == 7 else 0
            if new_direction:
                run = run + 1 if direction == new_direction else 2
                ring_transitions += 1
            else:
                run = 1
            direction = new_direction
            longest = max(longest, run)
        else:
            run = 1; direction = 0
        previous = current
    n = max(1, len(kinds)); count = max(1, len(events))
    vector = [math.log1p(len(events) / max(float(beats), .001)),
              math.log1p(len(kinds) / max(float(beats), .001)), slides/n,
              holds/n, touches/n, each/count, branches/n, chains/n, breaks/n,
              repeats/max(1, len(motions)), float(np.mean(motions)) if motions else 0,
              ring_transitions/max(1, len(events)-1), entropy(intervals), entropy(keys),
              float(max(F(0), end-F(str(beats)))), float(max_each)]
    return dict(vector=vector, attacks=len(events), objects=len(kinds), slides=slides,
                holds=holds, touches=touches, each=each, longest_ring=longest,
                keys=dict(Counter(keys)), tail_beats=vector[-2])


def risk_features(events, beats):
    """Statistics plus checker-oriented temporal occupation features.

    Element counts alone cannot distinguish a legal phrase from the same notes
    moved onto a slide head/tail or hold release. These extra values preserve
    the timing evidence needed by the checker-supervised risk head.
    """
    base=metrics(events,beats)['vector']; attacks=[]; by_key={i:[] for i in range(1,9)}
    slides=[]; releases=[]; lifetimes=[]; max_active=0
    for event in events:
        beat=F(event['beat']); attacks.append(float(beat)); parsed=[parse_object(t,event['bpm']) for t in event['objects']]
        for obj in parsed:
            kind = action_kind(obj, event['bpm'])
            if kind in ('tap','hold','slide'):
                key=int(obj['text'][0]); by_key[key].append(float(beat))
            if kind in ('hold','touch_hold'):
                life=float(object_tail(obj,event['bpm']));lifetimes.append(life)
                if kind=='hold':releases.append((float(beat)+life,int(obj['text'][0])))
            elif kind=='slide':
                for branch in obj['branches']:
                    parts=[note_timing('['+s['timing']+']',event['bpm']) for s in branch['segments'] if s['timing']]
                    if parts:
                        head=float(beat+parts[0][0]);tail=head+sum(float(x[1]) for x in parts)
                        slides.append((head,tail,obj['head'],branch['segments'][-1]['end']))
                        lifetimes.append(tail-float(beat))
    gaps=np.diff(sorted(set(attacks))) if len(set(attacks))>1 else np.array([8.])
    same=[b-a for values in by_key.values() for a,b in zip(values,values[1:])]
    same=same or [8.]
    head_contacts=tail_contacts=release_contacts=0
    for when,tail,head,end in slides:
        head_contacts+=sum(abs(t-when)<1e-7 for t in by_key[head])
        tail_contacts+=sum(abs(t-tail)<1e-7 for t in by_key[end])
    for when,key in releases:release_contacts+=sum(abs(t-when)<1e-7 for t in by_key[key])
    points=sorted(set(attacks+[s[0] for s in slides]+[s[1] for s in slides]))
    for point in points:max_active=max(max_active,sum(a<=point<=b for a,b,_,_ in slides))
    extra=[float(np.min(gaps)),float(np.quantile(gaps,.1)),float(min(same)),
           sum(g<.25 for g in same)/max(1,len(same)),head_contacts/max(1,len(events)),
           tail_contacts/max(1,len(events)),release_contacts/max(1,len(events)),
           max_active/8, max(lifetimes,default=0.)/8,float(np.mean(lifetimes)) if lifetimes else 0.,
           sum(x>2 for x in lifetimes)/max(1,len(lifetimes)),
           max((len(e['objects']) for e in events),default=0)/8]
    return np.asarray(base+extra,dtype=np.float32)


def audio_context(audio, start, end, duration, level, difficulty, bpm, chart_type='dx'):
    """Current phrase + preceding/following phrase + position/intensity context."""
    width = max(.05, end-start)
    pooled = []
    for a, b in ((start, end), (start-width, start), (end, end+width)):
        left = max(0, int(a*SR/HOP)); right = min(len(audio), int(b*SR/HOP))
        pooled.extend(np.asarray(audio[left:right]).mean(0).tolist() if right > left else [0.]*80)
    pooled.extend([level/15.9, difficulty/7, math.log2(max(bpm, 1))/9,
                   max(0., min(1., start/max(duration, .001))), width/16,
                   1. if chart_type=='dx' else 0.])
    return np.asarray(pooled, dtype=np.float32)


def render_cell(gap,content,bpm_text):
    # MaiMuriDX accepts integer {division}, not {#seconds}/decimal
    # divisions. A rational gap is represented with exact empty commas.
    divisor = math.gcd(4*gap.denominator, gap.numerator)
    division = 4*gap.denominator//divisor
    commas = gap.numerator//divisor
    if commas > 16384:
        # Rare non-integer subdivisions: encode one equivalent time cell,
        # explicitly pin every object's duration clock to the real BPM.
        # Restore the real tempo immediately; do not round its onset away.
        def fixed_clock(match):
            signature=match[1]
            if '##' in signature:
                wait,signature=signature.split('##',1)
                return '['+wait+'##'+f'{bpm_text}#'+signature+']'
            return '['+f'{bpm_text}#'+signature+']'
        anchored=re.sub(r'\[([^\]]+)\]',fixed_clock,content)
        return f'({float(F(bpm_text)/gap):.12g}){{4}}'+anchored+f',({bpm_text})'
    return '{'+str(division)+'}'+content+','*commas


def audio_document(body,bpm_text,offset,difficulty,level,title):
    title = str(title).replace('\n', ' ').replace('\r', ' ').replace('&', ' ')
    return (f'&title={title}\n&artist=\n&first={offset}\n&wholebpm={bpm_text}\n'
            f'&des={RELEASE_NAME} Hybrid\n&lv_{difficulty}={level:g}\n'
            f'&inote_{difficulty}={body}E\n')


def render_chart(events, bpm, offset, difficulty, level, title='Mai Go!!!!! Audio', end_beat=None,
                 preferred_tail_grid=False):
    """Lossless rational event grid. No forced 16-slot rhythm quantisation."""
    grouped = {}
    for event in events:
        beat = F(event['beat'])
        if beat < 0:
            raise ValueError('Negative event beat')
        grouped.setdefault(beat, []).extend(adapt_object(t, event['bpm'], bpm) for t in event['objects'])
    if not grouped:
        raise ValueError('No events to render')
    times = sorted(grouped)
    final = max(times[-1]+1, F(str(end_beat or 0)))
    if preferred_tail_grid:
        # The ending cell is silence, not a musical attack. Keep its printed
        # {division} on the same simple grid as Audio notes without moving any
        # existing note; permit at most one extra beat past the requested end.
        final=times[-1]+math.ceil(final-times[-1])
    # WHEN receipts use the decimal representation of the detected clock.
    # Retain it in the exported time controls so exact rational validation
    # compares the same tempo and offset.
    bpm_text = str(bpm)
    body = f'({bpm_text})'
    if times[0] > 0:
        body += render_cell(times[0], '', bpm_text)
    for i, beat in enumerate(times):
        gap = (times[i+1] if i+1 < len(times) else final)-beat
        body += render_cell(gap, '/'.join(grouped[beat]), bpm_text)
    return audio_document(body,bpm_text,offset,difficulty,level,title)


def section_hypotheses(audio, bpm, offset, phrase_beats=8):
    """Recurrence/energy evidence; intentionally no invented semantic labels."""
    duration = len(audio)*HOP/SR
    width = phrase_beats*60/bpm
    count = max(1, math.ceil((duration-offset)/width))
    blocks = []
    for i in range(count):
        a = max(0, int((offset+i*width)*SR/HOP)); b = min(len(audio), int((offset+(i+1)*width)*SR/HOP))
        blocks.append(np.asarray(audio[a:b]).mean(0) if b > a else np.zeros(80))
    block = np.asarray(blocks)
    energy = block[:, 77]
    q25, q75 = np.quantile(energy, [.25, .75])
    chroma = block[:, 64:76]
    chroma = chroma/(np.linalg.norm(chroma, axis=1, keepdims=True)+1e-6)
    similarity = chroma @ chroma.T
    sections = []
    for i in range(count):
        previous = [j for j in range(max(0, i-2)) if similarity[i, j] > .97 and abs(energy[i]-energy[j]) < .25]
        role = 'high_energy' if energy[i] >= q75 else 'low_energy' if energy[i] <= q25 else 'middle_energy'
        sections.append(dict(index=i, start_seconds=offset+i*width,
                             end_seconds=min(duration, offset+(i+1)*width),
                             role=role, repeated_from=previous[-1] if previous else None,
                             evidence='unsupervised_chroma_energy', semantic_label=None))
    return sections


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest()
