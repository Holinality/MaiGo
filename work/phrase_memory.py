"""Remember gestures at musically related phrases while ranking the beam.

The reference is always an earlier *generated* phrase on this beam. Fit
contributes timings only. No keys from a source chart are used or rewritten.
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
import re

import numpy as np

from chart_geometry_v4 import transform_text


def _clock(segment):
    """Local attack positions. Preserve fractions, including pickups in Fit."""
    if 'source_events' in segment:
        # A short lead-in rest can shift the whole song by a 64th. Use the
        # same downbeat as the dialogue planner, never move the actual cells.
        from phrase_dialogue import _fixed_beats
        return tuple(_fixed_beats(segment))
    if 'when_beats' in segment:
        return tuple(map(Fraction, segment['when_beats']))
    return None


def _profile(audio, onsets, rate, segment, sections):
    start, end = segment['start_seconds'], segment['end_seconds']
    if segment.get('silence') or end <= start:
        return None
    role = segment.get('semantic_label', 'unknown')
    if role == 'unknown':
        role = next((s['label'] for s in sections if
                     min(s['end_seconds'], end) - max(s['start_seconds'], start)
                     >= .65 * (end - start)), role)
    if role in {'start', 'end', 'break'}:
        return None
    a, b = round(start * rate), round(end * rate)
    if a < 0 or b > min(len(audio), len(onsets)) or b - a < 32:
        return None
    if np.median(audio[a:b, 77]) < .03:
        return None
    # Compare accent positions and pitch *movement*; a shared kick and
    # constant backing chord alone are weak evidence of a recurring melody.
    accents = np.array([p.max() for p in np.array_split(onsets[a:b], 32)])
    accents = np.maximum(0., accents - .5 * np.median(accents))
    pitch = np.array([p.mean(axis=0) for p in np.array_split(audio[a:b, 64:76], 16)])
    pitch -= pitch.mean(axis=1, keepdims=True)
    if (not np.isfinite(pitch).all() or not np.isfinite(accents).all()
            or np.ptp(accents) < .08 or np.linalg.norm(pitch) < 1e-5
            or np.linalg.norm(np.diff(pitch, axis=0)) < 1e-5):
        return None
    return (role, end - start, pitch.ravel() / np.linalg.norm(pitch),
            accents / np.linalg.norm(accents))


def _links(profiles, clocks):
    """Find a prior occurrence, giving consistent multi-phrase periods priority."""
    links = {}
    for i, current in enumerate(profiles):
        if current is None:
            continue
        role, width, pitch, accents = current
        best = -1.
        for j, previous in enumerate(profiles[:i]):
            if previous is None or previous[0] != role or abs(width / previous[1] - 1) > .15:
                continue
            melody = float(pitch @ previous[2])
            pulse = float(accents @ previous[3])
            if pulse < .62:
                continue
            affinity = min(1., .55 * melody + .45 * pulse)
            overlap = None
            if clocks[i] is not None and clocks[j] is not None:
                a, b = set(clocks[i]), set(clocks[j])
                if len(a & b) < 3:
                    continue
                overlap = 2 * len(a & b) / (len(a) + len(b))
                if overlap < .55:
                    continue
            continuing = i - 1 in links and links[i - 1][0] == j - 1
            if not (affinity >= .61 or (continuing and affinity >= .51)
                    or (overlap is not None and overlap >= .85
                        and (affinity >= .53 or pulse >= .90))):
                continue
            merit = affinity + .11 * continuing + .4 * (overlap or 0.)
            if (j == i-1 and overlap is not None and overlap >= .85
                    and affinity >= .58 and pulse >= .69):
                # Two consecutive answers can both resemble the same earlier
                # phrase. Keep the latest answer as the physical hand-off when
                # the opening grid also matches, so its side can alternate.
                opening = tuple(t for t in clocks[i] if t < 4)
                if len(opening) >= 3 and opening == tuple(t for t in clocks[j] if t < 4):
                    merit += .24
            if merit > best:
                best = merit
                links[i] = j, affinity, overlap
    return links


@lru_cache(maxsize=8192)
def _placements(chord):
    """All poses for one attack group. A whole callback shares ONE transform."""
    poses = defaultdict(list)
    for mirror in (False, True):
        for rotation in range(8):
            pose = tuple(sorted(transform_text(t, rotation, mirror) for t in chord))
            poses[pose].append((rotation, mirror))
    return poses


def _gesture(token):
    if token[0] in 'ABCDE':
        return 'touch_hold' if 'h' in token else 'touch'
    if 'h' in token:
        return 'hold'
    return 'slide' if len(token) > 1 else 'tap'


def _motif(row, clock):
    events = row['events']
    if clock is None:
        clock = tuple(Fraction(e['beat']) for e in events)
    if len(clock) != len(events):
        return {}
    result = {}
    previous = ()
    for beat, event in zip(clock, events):
        chord = tuple(sorted(re.sub(r'\[[^\]]*\]|[bxf]', '', t) for t in event['objects']))
        pads = tuple(int(t[0]) for t in chord if t[0].isdigit())
        # Relative hand spans survive rotations and reflection. A double tap,
        # a held pair and a wide slide opening remain distinct gestures.
        reach = tuple(sorted(min((a-b) % 8, (b-a) % 8) for a in pads for b in previous))
        span = tuple(sorted(min((a-b) % 8, (b-a) % 8)
                            for k, a in enumerate(pads) for b in pads[:k]))
        result[beat] = chord, tuple(sorted(map(_gesture, chord))), (reach, span)
        previous = pads
    return result


def _opening_pose(left, right):
    '''Identify one shared transform on an entire attack-aligned opening.'''
    from phrase_dialogue import LEFT_RIGHT, HALF_TURN, IDENTITY
    beats = {beat for beat in left if beat < 4}
    if len(beats) < 3 or beats != {beat for beat in right if beat < 4}:
        return None, 0.
    def bias(motif):
        keys = [token[0] for beat in beats for token in motif[beat][0] if token[0].isdigit()]
        if len(keys) < 3:
            return 0
        return sum(1 if key in '1234' else -1 for key in keys)/len(keys)
    same_side = bias(left) * bias(right) >= .25
    poses = {LEFT_RIGHT, HALF_TURN, IDENTITY}
    for beat in beats:
        poses.intersection_update(_placements(left[beat][0]).get(right[beat][0], ()))
        if not poses:
            break
    # Symmetric EACH chords can satisfy several transforms. An identical
    # layout must not earn a reflection bonus just by swapping object order.
    if IDENTITY in poses:
        return 'same', 1.8 if same_side else .35
    if LEFT_RIGHT in poses:
        return 'left_right', -1.25
    if HALF_TURN in poses:
        return 'rotation_180', -.22
    return None, .85 if same_side else 0.


def _compare(left, right):
    # Keep a recognisable opening and allow the cadence to answer differently.
    def weight(beat):
        return 2 if beat < 4 else 1
    total = sum(map(weight, left)) + sum(map(weight, right))
    placement = Counter()
    rhythm = gestures = spans = 0
    for beat in left.keys() & right.keys():
        a, b = left[beat], right[beat]
        w = 2 * weight(beat)
        rhythm += w
        if a[1] == b[1]:
            gestures += w
            if a[2] == b[2] and any(a[2]):
                spans += w
        for transform in _placements(a[0]).get(b[0], ()):
            placement[transform] += w
    aligned = max(placement.values(), default=0)
    score = (.20 * rhythm + .25 * gestures + .20 * spans + .35 * aligned) / total
    if aligned == total:
        # Literal tiling and rotating the entire eight beats are both weaker
        # answers than retaining the hook and changing its final gesture.
        kind = 'copy' if left == right else 'transformed'
        return score, kind, (.8 if kind == 'copy' else .10)
    return score, 'variation', max(-2.5, min(1.8, 6. * (.52 - score)))


class PhraseMemory:
    def __init__(self, audio, segments, sections, onsets, rate):
        self.segments = segments
        self.clocks = [_clock(s) for s in segments]
        profiles = [_profile(audio, onsets, rate, s, sections or ()) for s in segments]
        self.links = _links(profiles, self.clocks)
        self._motifs = {}
        self._comparisons = {}
        self._bar_keys = {}
        self._bar_costs = {}

    def _shape(self, index, row):
        if 'id' in row:
            key = index, row['id']
            cached = self._motifs.get(key)
            if cached is None:
                cached = _motif(row, self.clocks[index])
                self._motifs[key] = cached
            return cached
        key = index, id(row)
        if key not in self._motifs:
            # Keep fallback dict identity alive only when no logical id is present.
            self._motifs[key] = row, _motif(row, self.clocks[index])
        return self._motifs[key][1]

    def _match(self, index, path, row):
        j, affinity, _ = self.links[index]
        if j >= len(path) or not path[j] or not row:
            return None
        prior = path[j]
        key = (index, prior['id'], row['id']) if ('id' in prior and 'id' in row) else (index, id(prior), id(row))
        if key not in self._comparisons:
            left, right = self._shape(j, prior), self._shape(index, row)
            if min(len(left), len(right)) < 3:
                return None
            score, kind, delta = _compare(left, right)
            orientation, direction = _opening_pose(left,right)
            # Keep a genuine cadence change stronger than transforming the
            # entire phrase, even when that transform is a mirror.
            if kind == 'transformed':
                direction *= .4
            self._comparisons[key] = score, kind, (delta + direction) * min(1., affinity + .18), orientation
        return self._comparisons[key]

    def _bars(self, index, row):
        '''Compare gestures on their destination clock, ignoring global D8.'''
        if not row:
            return None, None
        key = index, row.get('id', id(row))
        if key not in self._bar_keys:
            from phrase_configuration import phrase_motifs
            clock = self.clocks[index]
            if clock is None:
                clock = tuple(Fraction(e['beat']) for e in row['events'])
            if not clock or clock[0] < 0 or clock[-1] >= 8:
                return None, None
            keys = phrase_motifs(row, clock=clock, min_attacks=3 if self.clocks[index] is not None else 4)
            self._bar_keys[key] = row, keys
        return self._bar_keys[key][1]

    def tiling_cost(self, index, path, row, *, wants_answer=False):
        '''Separate a two-bar hook from a third or fourth identical bar.'''
        first, second = self._bars(index,row)
        if first is None:
            return 0.
        count = 1
        if index and path and path[-1]:
            a, b = self._bars(index-1,path[-1])
            if b == first:
                count += 1 + int(a == first)
        count += int(second == first)
        # When the music calls for a cadence, repeating a complete bar
        # (even under D8) should not eclipse a viable distinct answer.
        if count > 2:
            return 3. * (count-2)
        if first == second:
            if wants_answer:
                return 2.
            # A different placement alone adds no new motif. Use the
            # orientation as a small tie-breaker on this exact bar rhythm.
            key = index, row.get('id', id(row))
            if key not in self._bar_costs:
                motif = self._shape(index,row)
                answer = {beat-4:event for beat,event in motif.items() if beat>=4}
                pose,_ = _opening_pose(motif,answer)
                self._bar_costs[key] = {'same':0., 'left_right':-.24,
                                        'rotation_180':-.17}.get(pose,-.12)
            return self._bar_costs[key]
        return 0.

    def cost(self, index, path, row):
        if index not in self.links:
            return 0.
        result = self._match(index, path, row)
        return float(result[2]) if result else 0.

    def fit_returns(self, index, beam, choices, composer, target, banned):
        """Offer intact generated gestures on a musically related Fit clock."""
        if index not in self.links or 'source_events' not in self.segments[index]:
            return []
        from phrase_dialogue import _crosses, _fixed_beats, is_fallback_mirror
        from mct_v4_core import metrics, fingerprint
        from difficulty_v041 import within
        from when_what_where import geometry_key
        reference,similarity,_=self.links[index]
        current,prior=self.segments[index],self.segments[reference]
        if similarity<.54 or 'source_events' not in prior:
            return []
        here,there=_fixed_beats(current),_fixed_beats(prior)
        opening=tuple(b for b in here if b<4)
        n=len(opening)
        if (n<3 or len(here)-n<2 or len(there)-n<2 or opening!=tuple(b for b in there if b<4)
                or any(b<0 or b>=8 for b in here+there)):
            return []
        flow=composer.hand_flow
        guard=composer.tempo_guard
        seeds={}
        for _,path,_,_ in beam:
            source=path[reference]
            if not source or source.get('bar_return',{}).get('depth',0)>=2:
                continue
            seeds.setdefault(source['id'],source)
            if len(seeds)>=2:
                break
        results=[]
        ordered=sorted((pair for pair in choices if not is_fallback_mirror(pair[1])),
                       key=lambda pair: pair[0]+flow.selection_cost(index,current,pair[1]))
        from phrase_dialogue import (LEFT_RIGHT, HALF_TURN, IDENTITY, _segment_clock_info,
                                     _risk_delta, phrase_supported)
        prior_clock=_segment_clock_info(prior)
        current_clock=_segment_clock_info(current)
        actual=[(float(Fraction(e['start']))-current['start_seconds'])*current['bpm']/60
                for e in current['source_events']]
        def mismatch(vec):
            return float(np.mean(np.abs((vec[:11]-target[:11])/np.maximum(.05,composer.ys[:11]))))
        pose_names = {IDENTITY:'same', LEFT_RIGHT:'left_right', HALF_TURN:'rotation_180'}
        version = getattr(composer,'game_version',None)
        overlap = self.links[index][2] or 0.
        seen = set(banned)
        risk_pairs = []
        # Match the source and destination using the same complete gestures.
        # A slide crossing the barline may need a longer opening. Try a
        # six-beat cut only on verified clocks, keeping the cadence separate.
        complete = (current_clock is not None and prior_clock is not None and
                    current_clock[1] is not None and prior_clock[1] is not None)
        def boundaries(source):
            for boundary in ((4,6) if complete else (4,)):
                beats = tuple(b for b in here if b < boundary)
                if (beats != tuple(b for b in there if b < boundary)
                        or min(len(here),len(there)) <= len(beats)):
                    continue
                group = list(zip(beats,source['events']))
                if (not _crosses(group,boundary,prior,prior_clock)
                        and not _crosses(group,boundary,current,current_clock)):
                    yield boundary, beats
                    break
            # A complete musical answer can preserve a gesture spanning
            # either internal boundary. It must finish on both real clocks.
            if (complete and here==there and index==reference+1 and similarity>=.60
                    and not source.get('bar_return') and not source.get('abac_style')
                    and not source.get('touch_sweep') and not source.get('tap_route')
                    and not source.get('accent_motion')
                    and not source.get('donor_blocks') and not is_fallback_mirror(source)):
                group = list(zip(here,source['events']))
                if (not _crosses(group,8,prior,prior_clock)
                        and not _crosses(group,8,current,current_clock)):
                    yield 8, tuple(here)

        def offer(source, row, pose, layout, boundary, cost, contrast):
            n = len(layout)
            events=[dict(event,beat=str(beat)) for event,beat in zip(layout+row['events'][n:],here)]
            motif=fingerprint([(e['beat'],e['objects'],e['bpm']) for e in events])
            identity='return:'+fingerprint([reference,source['id'],row['id'],motif])
            if identity in seen:
                return False
            provenance=dict(segment=reference,source=source['id'],attacks=n,beats=boundary,
                            placement=pose_names[pose],
                            depth=1+source.get('bar_return',{}).get('depth',0))
            candidate=dict(row,id=identity,source_id=row.get('source_id',row['id']),
                           events=events,bar_return=provenance,motif=motif)
            candidate.pop('music_accent',None)
            if (not guard.fits(index,candidate,current['bpm']) or
                    not within(candidate,current['bpm'],composer.strain_limits,actual)
                    or (version is not None and not phrase_supported(events,version))):
                return False
            effort=flow.selection_cost(index,current,candidate)
            baseline=flow.selection_cost(index,current,row)
            if effort>baseline+.5 or effort>=2.5:
                return False
            stats=metrics(events,8)
            y=np.asarray(stats['vector'],dtype=np.float32)
            candidate.update(stats=stats,y=y,where_geometry=geometry_key(events))
            # Only a changed cadence earns a variation bonus. Whole mirrors
            # retain their original donor identity and repetition penalties.
            delta=mismatch(y)-mismatch(row['y'])
            recall = min(1., max(0., (similarity-.54)/.14)) * overlap if contrast else 0.
            reward = {IDENTITY:.25, LEFT_RIGHT:3., HALF_TURN:1.35}[pose]
            credit = 1.5*similarity+reward*recall if contrast else 0.
            results.append((cost+2.*delta-credit,candidate))
            risk_pairs.append((row,candidate))
            seen.add(identity)
            return True

        for source in seeds.values():
            if len(source['events']) != len(there) or not ordered:
                continue
            for boundary, beats in boundaries(source):
                n = len(beats)
                first = source['events'][:n]
                if sum(t[0] in 'ABCDE' for e in first for t in e['objects']) > 1:
                    continue
                # Transform generated actions, never the original Fit lanes.
                layouts = {}
                unique = set()
                for pose in (IDENTITY,LEFT_RIGHT,HALF_TURN):
                    layout = [dict(e,objects=[transform_text(t,*pose) for t in e['objects']])
                              for e in first]
                    key = tuple(tuple(sorted(e['objects'])) for e in layout)
                    if key not in unique:
                        unique.add(key)
                        layouts[pose] = layout
                if boundary==8:
                    # The reprise borrows no tail from another donor. Use the
                    # current shortlist only as a local cost reference.
                    score,anchor = ordered[0]
                    score += 2.*max(0.,mismatch(source['y'])-mismatch(anchor['y']))
                    for pose,layout in layouts.items():
                        if pose != IDENTITY:
                            offer(source,source,pose,layout,boundary,score,False)
                    continue
                quotas = {IDENTITY:1, LEFT_RIGHT:4, HALF_TURN:2}
                for cost,row in ordered[:24]:
                    if (row.get('abac_style') or row.get('touch_sweep') or row.get('tap_route')
                            or row.get('accent_motion') or row.get('donor_blocks')
                            or len(row['events'])!=len(here)
                            or _crosses(list(zip(beats,row['events'])),boundary,current,current_clock)):
                        continue
                    tail = row['events'][n:]
                    if (here[n:]==there[n:] and [e['objects'] for e in tail]==
                            [e['objects'] for e in source['events'][n:]]):
                        continue
                    contrast = (here[n:] != there[n:] or
                                geometry_key(tail) != geometry_key(source['events'][n:]))
                    for pose,layout in layouts.items():
                        if quotas[pose] and offer(source,row,pose,layout,boundary,cost,contrast):
                            quotas[pose]-=1
                    if not any(quotas[p] for p in layouts):
                        break
        if results and getattr(composer,'risk_weight',0.):
            results=[(cost+max(0.,float(delta)),row)
                     for (cost,row),delta in zip(results,_risk_delta(composer,risk_pairs))]
        return results

    def report(self, path):
        rows = []
        for i, (j, affinity, overlap) in self.links.items():
            result = self._match(i, path, path[i]) if i < len(path) else None
            if result is None:
                continue
            score, kind, cost, orientation = result
            rows.append(dict(segment=i, reference=j,
                             start_seconds=float(self.segments[i]['start_seconds']),
                             reference_seconds=float(self.segments[j]['start_seconds']),
                             acoustic_similarity=round(affinity, 4),
                             locked_overlap=None if overlap is None else round(overlap, 4),
                             motif_similarity=round(score, 4), kind=kind, opening_pose=orientation,
                             cost=round(cost, 4)))
        return dict(policy='phrase_memory_v2_mirror', links=len(rows), phrases=rows,
                    mean_similarity=round(sum(r['motif_similarity'] for r in rows) / max(1, len(rows)), 4))
