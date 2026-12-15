"""Opt-in AB A' C variations inside one eight-beat phrase.

A phrase must span two complete four-beat bars with musical evidence for a
return on beat four. The gate never reads source note geometry. A proposal
only changes the placement of complete gestures on an existing clock.
"""
from fractions import Fraction
from functools import lru_cache
import re

import numpy as np

from chart_geometry_v4 import transform_text
from difficulty_v041 import within
from mct_game_versions import phrase_supported
from mct_v4_core import metrics, object_tail, risk_features
from chart_schema_v3 import parse_object
from when_what_where import geometry_key, variation


def _origin(segment):
    """Local downbeat for analysis only. Never quantize the Fit output clock."""
    begin = Fraction(segment.get('begin_beat', 0))
    cells = segment.get('cells')
    if cells:
        # A short initial rest such as {64}, can shift every later bar by
        # 1/16 beat. Only follow a sub-sixteenth-note phase when the cells
        # actually span two full bars. A pickup inside a bar is not a reset.
        first = Fraction(cells[0]['beat'])
        if (0 < first - begin <= Fraction(1, 8)
                and Fraction(cells[-1]['end_beat']) - first == 8):
            return first
    return begin


def _fixed_beats(segment):
    if 'source_events' in segment:
        begin = _origin(segment)
        return [Fraction(c['beat']) - begin for c in segment['source_events']]
    if 'when_beats' in segment:
        return list(map(Fraction, segment['when_beats']))
    return None


def _rhythm(beats):
    """Two matching A grids and two audible answers, all on the same clock."""
    parts = [[], [], [], []]
    for t in beats:
        if not 0 <= t < 8:
            return None
        parts[int(t // 2)].append(t % 2)
    a, _, echo, _ = parts
    if min(map(len, parts)) < 2 or a[0] != 0 or echo != a:
        return None
    return parts


def _clock(segment):
    """Quarter-beat boundaries in seconds, including intra-phrase Fit BPM changes."""
    if (segment.get('silence') or segment.get('source_events') == []
            or segment.get('when_beats') == ()):
        return None
    grid = np.arange(33) / 4.
    if segment.get('cells'):
        cells = segment['cells']
        beats = [float(Fraction(c['beat'])) for c in cells] + [float(Fraction(cells[-1]['end_beat']))]
        seconds = [float(Fraction(c['start'])) for c in cells] + [float(Fraction(cells[-1]['end']))]
        grid += float(_origin(segment))
        if beats[0] > grid[0] + 1e-6 or beats[-1] < grid[-1] - 1e-6:
            return None
        return np.interp(grid, beats, seconds)
    seconds = segment['start_seconds'] + grid * (60. / segment['bpm'])
    return seconds if seconds[-1] <= segment['end_seconds'] + 1e-5 else None


def _features(audio, evidence, rate, segment):
    seconds = _clock(segment)
    if seconds is None:
        return None
    edges = np.rint(seconds * rate).astype(int)
    if edges[0] < 0 or edges[-1] > len(audio) or np.any(np.diff(edges) < 1):
        return None
    frames = audio[edges[0]:edges[-1], 64:78]
    if not np.isfinite(frames).all() or np.median(frames[:, 13]) < .03:
        return None
    # Measure the accent around each slot, not only just after the beat.
    pulse = [np.max(evidence[max(0, a - (b-a)//2):a + (b-a+1)//2])
             for a, b in zip(edges, edges[1:])]
    pitch = [np.mean(audio[a:b, 64:76], axis=0, dtype=np.float64)
             for a, b in zip(edges[::2], edges[2::2])]
    return np.asarray(pulse, dtype=np.float64), np.asarray(pitch)


def _similarity(left, right):
    def cosine(a, b):
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.vdot(a, b) / norm) if norm > 1e-7 else 0.

    # Remove the common chroma floor to distinguish changes of pitch
    # behind a repeating kick. A flat feature lane is not repeat evidence.
    pulse = cosine(left[0], right[0])
    pitch = cosine(*(p - p.mean(axis=1, keepdims=True) for p in (left[1], right[1])))
    return .45 * pulse + .55 * pitch


def _evidence(audio, segment, sections, onsets, rate):
    start, end = segment['start_seconds'], segment['end_seconds']
    if (segment.get('begin_beat', 0) % 4 or segment.get('note_end_seconds',end) < end
            or segment.get('semantic_label') in {'start','break','end'}):
        return None
    # A dominant role covering just over half a window is not enough. A
    # different section must not start in the middle of the proposed pair.
    tolerance = min(.065, (end-start)/64.)
    if sections and not any(s['start_seconds'] <= start+tolerance and s['end_seconds'] >= end-tolerance
                            and s['label'] not in {'start','end','break'} for s in sections):
        return None
    beats = _fixed_beats(segment)
    parts = _rhythm(beats) if beats is not None else None
    if beats is not None and parts is None:
        # Don't consume a cooldown slot when there is no playable echo grid.
        return None
    cadence = parts is not None and parts[1] != parts[3]
    data = _features(audio, onsets, rate, segment)
    if data is None:
        return None
    pulse, pitch = data
    # A detected beat phase alone says nothing about the bar opening.
    # Require two prominent entries, other attacks and a distinct B and C.
    if (not np.isfinite(pulse).all() or min(pulse[0],pulse[16]) < max(.12, .40*pulse.max())
            or min(pulse.reshape(4,8).max(1)) < .10 or np.ptp(pulse) < .12):
        return None
    a,b,echo,c = list(zip(np.split(pulse,4),np.split(pitch,4)))
    similarity = _similarity(a, echo)
    # A sustained harmony can run from A into B. Compare each answer to
    # both A attacks instead of vetoing the phrase on one adjacent pair.
    b_match = .5 * (_similarity(a,b) + _similarity(echo,b))
    c_match = .5 * (_similarity(a,c) + _similarity(echo,c))
    contrast = similarity - .5 * (b_match + c_match)
    change = 1. - _similarity(b,c)
    if (similarity < (.66 if cadence else .72) or contrast < .06
            or max(b_match, c_match) > .90 or change < .14):
        return None
    chance = min(.80, .34 + .75*(similarity-.70) + .65*contrast + .25*change
                 + (.21 if cadence else 0.))
    return dict(similarity=round(similarity,4), contrast=round(contrast,4),
                cadence_change=round(change,4), clock_cadence=cadence,
                phase_beats=float(_origin(segment)-segment.get('begin_beat',0)),
                probability=round(chance,4))


@lru_cache(maxsize=16384)
def _shape(token):
    return re.sub(r'\[[^\]]*\]|[bxf]', '', token)


def _layout(group, rotation=0, mirror=False):
    return tuple((beat % 2, tuple(sorted(transform_text(_shape(t),rotation,mirror)
                                        for t in event['objects'])))
                 for beat,event in group)


def _orientations(group, expected, *, opening=False, allow_mirror=False):
    # Prefer keeping the original geometry when it is already an answer.
    for mirror in ((False,True) if allow_mirror else (False,)):
        for rotation in range(8):
            if opening:
                if _layout(group[:1],rotation,mirror)[0][1] == expected[0][1]:
                    yield rotation, mirror
            elif _layout(group,rotation,mirror) == expected:
                yield rotation, mirror


def _segments(row, segment, fixed_beats=None):
    """Split on the destination beat grid. Fit exposes times, never its keys."""
    beats = fixed_beats if fixed_beats is not None else _fixed_beats(segment)
    if beats is None:
        beats = [Fraction(item['beat']) for item in row['events']]
    if len(beats) != len(row['events']) or _rhythm(beats) is None:
        return None
    groups = [[],[],[],[]]
    for beat,event in zip(beats,row['events']):
        groups[int(beat//2)].append((beat,event))
    return groups


def _segment_clock_info(segment):
    if not segment.get('cells'):
        return None
    origin = _origin(segment)
    cells = {Fraction(c['beat'])-origin: c for c in segment['source_events']}
    grid = _clock(segment)
    return cells, grid


def _crosses(group, boundary, segment, clock_info=None):
    """An action keeps its attack tempo when the Fit clock changes mid-note."""
    timed = [(beat, object_tail(parse_object(token,e['bpm']), e['bpm']))
             for beat,e in group for token in e['objects'] if '[' in token]
    if not timed:
        return False
    if not segment.get('cells'):
        return any(beat + duration > boundary for beat,duration in timed)
    cells, grid = clock_info if clock_info is not None else _segment_clock_info(segment)
    if grid is None:
        return True
    return any(float(Fraction(cells[beat]['start'])) + float(duration)*60/cells[beat]['bpm']
               > grid[boundary*4] + 1e-7 for beat,duration in timed)


LEFT_RIGHT = (7, True)
HALF_TURN = (4, False)
IDENTITY = (0, False)
# Placements are relative to the first A, not to the donor's existing echo.
# QUOTAS limits additional transformed candidates per style. Native echoes
# keep their existing donor slots and are reported separately.
PLACEMENTS = (LEFT_RIGHT, HALF_TURN, IDENTITY, (1,False), (7,False), (2,False), (6,False))
OPTIONS = tuple((p, False) for p in PLACEMENTS) + ((LEFT_RIGHT, True),)
QUOTAS = {'echo_mirror':4, 'rotation_180':3, 'return':2, 'rotation':4, 'mirror':2}
# A mirror can offset about half a point of ordinary seam cost (2.6x),
# but a forced reach still outweighs that preference on the full route.
PREFERENCE = {'echo_mirror':1.65, 'rotation_180':.35, 'return':.03}


def _style(placement, mirror_cadence=False):
    if mirror_cadence:
        return 'mirror'
    if placement == LEFT_RIGHT:
        return 'echo_mirror'
    if placement == HALF_TURN:
        return 'rotation_180'
    return 'return' if placement == IDENTITY else 'rotation'


def is_fallback_mirror(row):
    """Only an intentional A-to-A' reflection belongs in the primary pool."""
    return bool(row and (row.get('geometry',{}).get('mirror') or row.get('abac_style') == 'mirror'))


def _outer_echo(a, echo):
    """Only replace matching outer gestures. Keep flags and exact hold durations."""
    def accents(event):
        return sorted(token[1:] if re.fullmatch(r'[1-8][bx]*(?:h\[\d+:\d+\])?', token) else '!'
                      for token in event['objects'])
    for (_,opening),(_,answer) in zip(a,echo):
        flags = accents(opening)
        if not 1 <= len(flags) <= 2 or '!' in flags or flags != accents(answer):
            return False
    return True


def _alignment(row, segment, placement, *, mirror_cadence=False, fixed_beats=None, clock_info=None):
    groups = _segments(row,segment,fixed_beats=fixed_beats)
    if groups is None:
        return None
    a,b,echo,c = groups
    wanted_a = _layout(a,*placement)
    opening, response = _layout(a), _layout(b)
    if placement != IDENTITY and wanted_a == opening:
        return None
    # Swapping the written order of two simultaneous notes changes no
    # gesture. Do not award ABAC to A A A' C or A B B C.
    if response in (opening, wanted_a):
        return None
    if clock_info is None:
        clock_info = _segment_clock_info(segment)
    # Keep a slide, its release and any simultaneous gesture together.
    if _crosses(a+b,4,segment,clock_info):
        return None
    align_a = next(_orientations(echo,wanted_a,allow_mirror=placement == LEFT_RIGHT),None)
    # Retain the donor's move when a rigid orientation already works.
    # A non-rigid echo can borrow only the opening's outer-key positions.
    # Holds must end inside each A, including on a changing Fit clock.
    if align_a is None:
        if (mirror_cadence or placement not in (LEFT_RIGHT, HALF_TURN)
                or not _outer_echo(a,echo) or _crosses(a,2,segment,clock_info)
                or _crosses(echo,6,segment,clock_info)):
            return None
    # A reflected or rotated copy of all of AB is still AB A' B'. Such a
    # donor may play normally, but must not earn the ABAC preference.
    if next(_orientations(c,response,allow_mirror=True),None) is not None:
        return None
    # The cadence answers B independently. Keep its native direction if it
    # already provides a distinct ending. Never mirror C just to mirror A'.
    wanted_b = _layout(b,*LEFT_RIGHT) if mirror_cadence else response
    options = list(_orientations(c,wanted_b,opening=True,allow_mirror=mirror_cadence))
    if mirror_cadence:
        options.sort(key=lambda transform: transform != align_a)
    else:
        options = list(dict.fromkeys([IDENTITY,*options]))
    for align_c in options:
        if align_c != align_a and _crosses(echo,6,segment,clock_info):
            continue
        answer = _layout(c,*align_c)
        if answer in (wanted_b, wanted_a, opening) or answer[-1] == wanted_b[-1]:
            continue
        return groups,align_a,align_c
    return None


def _variant(row, segment, placement, *, mirror_cadence=False, fixed_beats=None, clock_info=None):
    if 'when_beats' in segment and tuple(Fraction(e['beat']) for e in row['events']) != tuple(
            Fraction(beat) for beat in segment['when_beats']):
        return None
    matched = _alignment(row,segment,placement,mirror_cadence=mirror_cadence,
                         fixed_beats=fixed_beats,clock_info=clock_info)
    if matched is None:
        return None
    (a,b,echo,c),align_a,align_c = matched
    style = _style(placement,mirror_cadence)
    if align_a == align_c == (0,False):
        return dict(row,abac_native=True,abac_style=style)
    events = [e for _,e in a+b]
    route = a if align_a is None else echo
    transform = placement if align_a is None else align_a
    events.extend(dict(dest,objects=[transform_text(t,*transform) for t in src['objects']])
                  for (_,src),(_,dest) in zip(route,echo))
    events.extend(dict(e,objects=[transform_text(t,*align_c) for t in e['objects']])
                  for _,e in c)
    stats = metrics(events, row['beats'])
    echo_source = 'donor_echo'
    if align_a is None:
        has_hold = any('h' in token for _,e in a for token in e['objects'])
        echo_source = 'opening_holds' if has_hold else 'opening_taps'
    transforms = dict(placement=placement, echo=transform, cadence=align_c,
                      echo_source=echo_source)
    # The transition critic caches across segments by row ID. Two Fit
    # clocks can split the same donor into different A/B/A'/C groups.
    partition = (len(a),len(b),len(echo))
    route_id = f'opening:{placement}' if align_a is None else str(align_a)
    return dict(row,id=f"abac:{row['id']}:{partition}:{route_id}:{align_c}",
                source_id=row.get('source_id',row['id']), abac_transform=transforms,abac_style=style,
                events=events, stats=stats, y=np.asarray(stats['vector'],dtype=np.float32),
                where_geometry=geometry_key(events))


def _allowed(composer, index, segment, original, candidate, *, mapped=None, original_cost=None):
    if mapped is None:
        source = segment.get('source_events')
        if source is not None:
            mapped = [(float(Fraction(cell['start'])) - segment['start_seconds'])*segment['bpm']/60
                      for cell in source]
    if not within(candidate,segment['bpm'],composer.strain_limits,mapped):
        return False
    if composer.game_version is not None and not phrase_supported(candidate['events'],composer.game_version):
        return False
    flow = composer.hand_flow
    effort = flow.selection_cost(index,segment,candidate)
    base = flow.selection_cost(index,segment,original) if original_cost is None else original_cost
    return effort <= base+.02 and effort < .95


def _risk_delta(composer, pairs):
    if not composer.risk_weight:
        return np.zeros(len(pairs))
    import torch
    features = np.stack([risk_features(row['events'],row['beats']) for pair in pairs for row in pair])
    with torch.inference_mode():
        x = torch.tensor((features-composer.rm)/composer.rs,device=composer.device)
        values = composer.model.risk(x).sigmoid().reshape(-1,2).cpu().numpy()
    return composer.risk_weight*(values[:,1]-values[:,0])


class PhraseDialogue:
    """A seeded decision once per recognized phrase, shared across retries."""
    def __init__(self, audio, segments, sections, onsets, rate, seed):
        self.segments = segments
        self.decisions = {}
        self._eligible = {}
        last = -2
        phase = None
        for i,segment in enumerate(segments):
            evidence = _evidence(audio,segment,sections,onsets,rate)
            if not evidence:
                continue
            start = segment['start_seconds']
            # Systematic sampling keeps isolated eligible returns spread across
            # the song. The first trial still uses the original seeded draw.
            if phase is None:
                phase = variation(seed,start,'abac',i)
            cooldown = i-last < 2
            draw = phase
            enabled = not cooldown and draw < evidence['probability']
            if not cooldown:
                phase = (phase - evidence['probability']) % 1.
            if enabled:
                last = i
            self.decisions[start] = dict(segment=i, start_seconds=start, **evidence,
                                         draw=round(draw,6), cooldown=cooldown,
                                         sampled=enabled, candidates=0)

    def reserve(self, rows, ordered, start, *, composer=None):
        """Find related gestures before the diversity cut, inside the legal pool."""
        decision = self.decisions.get(start)
        if not decision or not decision['sampled']:
            return []
        segment = self.segments[decision['segment']]
        free_clock = 'source_events' not in segment and 'when_beats' not in segment
        # A fixed grid is specific to this segment. Only free-clock eligibility
        # can be shared across phrases, never a playability verdict.
        eligible = self._eligible if free_clock else {}
        fixed_beats = _fixed_beats(segment)
        clock_info = _segment_clock_info(segment)
        reserved, playable = [], []
        slot = decision['segment']
        guard = getattr(composer, 'tempo_guard', None)
        for index in ordered[:768]:
            if index not in eligible:
                eligible[index] = any(
                    _alignment(rows[index],segment,p,fixed_beats=fixed_beats,clock_info=clock_info) is not None
                    for p in (LEFT_RIGHT,HALF_TURN,IDENTITY))
            if not eligible[index]:
                continue
            reserved.append(index)
            if composer is None:
                if len(reserved) >= 12:
                    break
                continue
            # Geometry alone can fill every reserved slot with echoes that are
            # impossible on the destination clock. Prefer proven orientations,
            # keeping some other shapes for the later full D8 expansion.
            row = rows[index]
            for priority, placement in enumerate((LEFT_RIGHT,HALF_TURN,IDENTITY)):
                variant = _variant(row,segment,placement,fixed_beats=fixed_beats,clock_info=clock_info)
                if variant is None or (guard and not guard.fits(slot,variant,segment['bpm'])):
                    continue
                if _allowed(composer,slot,segment,row,variant):
                    playable.append((priority,index))
                    break
            if len(playable)>=12:
                break
        preferred = [i for _,i in sorted(playable,key=lambda pair:pair[0])[:8]]
        return list(dict.fromkeys(preferred+reserved))[:12]

    def expand(self, composer, choices, start, banned, target, weights):
        decision = self.decisions.get(start)
        if not decision or not decision['sampled']:
            return choices
        index = decision['segment']
        segment = self.segments[index]
        # Musical preference only affects eligible, playable echoes. The
        # original pool, learned risk and full-chart checks stay in force.
        originals, variants = list(choices), []
        # Rank a musically supported reprise alongside the donor's normal
        # form. Hard clock, strain and hand checks still precede this credit.
        bonus = .70 + .65*decision['similarity'] + decision['probability']
        def distance(y):
            return float(np.mean(np.square((y-target)/composer.ys)*weights))
        seen = set(banned)
        added = dict.fromkeys(QUOTAS,0)
        native = dict.fromkeys(QUOTAS,0)
        fixed_beats = _fixed_beats(segment)
        clock_info = _segment_clock_info(segment)
        source = segment.get('source_events')
        mapped = ([(float(Fraction(cell['start'])) - segment['start_seconds'])*segment['bpm']/60
                   for cell in source] if source is not None else None)
        guard = getattr(composer, 'tempo_guard', None)
        rejected_tempo = rejected_motion = 0
        for pos,(score,row) in enumerate(choices):
            if is_fallback_mirror(row) or row.get('donor_blocks') or row.get('beats') != 8:
                continue
            for placement, mirror_cadence in OPTIONS:
                style = _style(placement,mirror_cadence)
                if added[style] >= QUOTAS[style]:
                    continue
                candidate = _variant(row, segment, placement, mirror_cadence=mirror_cadence,
                                     fixed_beats=fixed_beats, clock_info=clock_info)
                if not candidate or candidate['id'] in seen:
                    continue
                if guard is not None and not guard.fits(index,candidate,segment['bpm']):
                    rejected_tempo += 1
                    continue
                if not _allowed(composer,index,segment,row,candidate,mapped=mapped):
                    rejected_motion += 1
                    continue
                seen.add(candidate['id'])
                benefit = bonus + PREFERENCE.get(style,0.)
                if candidate.get('abac_native'):
                    # An unchanged bank row may already carry a natural echo.
                    # Never move an ordinary option into the mirror reserve.
                    if not mirror_cadence:
                        originals[pos] = (score-benefit,candidate)
                        native[style] += 1
                    continue
                delta = max(0.,distance(candidate['y'])-distance(row['y']))
                variants.append((score+delta-benefit,row,candidate))
                added[style] += 1
            if added == QUOTAS:
                break
        if variants:
            risks = _risk_delta(composer,[(old,new) for _,old,new in variants])
            originals.extend((score+max(0.,float(risk)),candidate)
                             for (score,_,candidate),risk in zip(variants,risks))
        styles = [row['abac_style'] for _,row in originals
                  if row.get('abac_style') and not is_fallback_mirror(row)]
        decision['rejected_tempo'] = rejected_tempo
        decision['rejected_motion_or_limit'] = rejected_motion
        decision['candidates'] = len(styles)
        decision['echo_mirrors'] = styles.count('echo_mirror')
        decision['half_turns'] = styles.count('rotation_180')
        decision['native_by_style'] = native
        decision['added_by_style'] = added
        decision['mirror_reserve'] = added['mirror']
        return sorted(originals,key=lambda item:item[0])

    def report(self, path):
        phrases = []
        for decision in self.decisions.values():
            row = path[decision['segment']] or {}
            selected = bool(row.get('abac_style'))
            reason = ('selected' if selected else 'cooldown' if decision.get('cooldown')
                      else 'not_sampled' if not decision['sampled']
                      else 'no_eligible_variant' if not decision['candidates']
                      else 'not_in_final_path')
            phrases.append(dict(decision, selected=selected, style=row.get('abac_style'), reason=reason))
        return dict(policy='two-bar-abac-v5', beats_per_bar=4, bars=2,
                    echo_mirror_segments=[p['segment'] for p in phrases if p['style']=='echo_mirror'],
                    half_turn_segments=[p['segment'] for p in phrases if p['style']=='rotation_180'],
                    mirror_fallback_segments=[i for i,row in enumerate(path) if is_fallback_mirror(row)],
                    recognized=len(phrases), selected=sum(p['selected'] for p in phrases),
                    phrases=phrases)
