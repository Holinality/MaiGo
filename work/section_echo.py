"""Optional four-beat answers to a musically verified Audio reference.

Only the destination's outer keys may change. The beam owns the reference
prefix, and the receiving row owns every clock, modifier and duration.
"""
from fractions import Fraction
from functools import lru_cache

import numpy as np

from chart_geometry_v4 import map_key
from chart_schema_v3 import parse_object
from mct_v4_core import fingerprint, metrics, occupied_end
from phrase_dialogue import HALF_TURN, LEFT_RIGHT, _allowed, _risk_delta, is_fallback_mirror
from when_what_where import geometry_key


@lru_cache(maxsize=2048)
def _bars(beats):
    grid = tuple(map(Fraction, beats))
    if (not grid or grid[0] < 0 or grid[-1] >= 8
            or any(a >= b for a, b in zip(grid, grid[1:]))):
        return (), ()
    return tuple(b for b in grid if b < 4), tuple(b-4 for b in grid if b >= 4)


def _clock(row):
    return _bars(tuple(e['beat'] for e in row['events']))


@lru_cache(maxsize=4096)
def _outer(token, bpm):
    # A slide is never a tap, even if its head is a plain digit. A complete
    # track, touch or mixed chord has to keep its destination geometry.
    obj = parse_object(token, bpm)
    if obj['kind'] not in ('tap', 'hold'):
        return None
    return obj['kind'], 'b' in token, 'x' in token


def _ordered(event):
    objects = event['objects']
    if not 1 <= len(objects) <= 2:
        return ()
    kinds = [_outer(t, event['bpm']) for t in objects]
    if None in kinds:
        return ()
    return tuple(sorted(range(len(kinds)), key=kinds.__getitem__))


def _align(source, opening):
    pairs = []
    for i, (a, b) in enumerate(zip(source, opening, strict=True)):
        left, right = _ordered(a), _ordered(b)
        if left and len(left) == len(right):
            pairs.append((i, left, right))
    # A few chord or sustained-gesture differences may articulate an answer.
    # Do not call two coincident notes a four-beat motif.
    if len(pairs) < 3 or 3*len(pairs) < 2*len(opening):
        return ()
    return pairs


def _layout(source, events, pairs, pose):
    revised = list(events)
    changed = reflected = False
    for i, left, right in pairs:
        a, b = source[i]['objects'], events[i]['objects']
        tokens = list(b)
        for j, k in zip(left, right, strict=True):
            tokens[k] = str(map_key(a[j][0], *pose)) + b[k][1:]
        # A symmetric EACH cannot masquerade as a left/right answer.
        reflected |= sorted(t[0] for t in a) != sorted(t[0] for t in tokens)
        changed |= sorted(tokens) != sorted(b)
        revised[i] = dict(events[i], objects=tokens)
    return revised if changed and reflected else None


def _sources(reference, beam, seam):
    seen = set()
    for _, path, _, _ in beam:
        if reference >= len(path):
            continue
        source = path[reference]
        if (not source or source['id'] in seen or is_fallback_mirror(source)
                or source.get('section_echo') or source.get('bar_return')):
            continue
        seen.add(source['id'])
        bars = _clock(source)
        grid = bars[int(seam)]
        events = source['events']
        cut = len(bars[0])
        # In particular, an earlier Slide can still be in flight as the
        # second bar starts. Do not excerpt a bar from a continuing action.
        if len(grid) < 3 or occupied_end(events[:cut]) > 4:
            continue
        if seam and occupied_end(events[cut:]) > 8:
            continue
        yield source, path, grid, (events[cut:] if seam else events[:cut])
        if len(seen) >= 3:
            break


def planned_echoes(index, answer, beam, choices, composer, target, banned):
    """Use the strongest playable reference, trying at most one alternative."""
    for option in (answer, *answer.get('alternatives', ())[:1]):
        proposals = echo_choices(index, option['reference'], beam, choices, composer,
                                 target, banned, seam=option['seam'])
        if proposals:
            return proposals
    return []


def echo_choices(index, reference, beam, choices, composer, target, banned, *, seam=False):
    """Return new rows only. The caller verifies the musical reference and
    binds each proposal to its actual source row during beam expansion.
    """
    guard = getattr(composer, 'tempo_guard', None)
    flow = getattr(composer, 'hand_flow', None)
    music = getattr(composer, 'music_plan', None)
    if (reference is None or not 0 <= reference < index or (seam and reference != index-1)
            or not choices or guard is None or flow is None or not hasattr(composer, 'game_version')
            or getattr(composer, 'planning_mode', 'joint') not in ('joint','accent-first')):
        return []
    segments = guard.segments
    segment = segments[index]
    if any(s.get('silence') or 'source_events' in s or 'when_beats' in s
           for s in (segments[reference], segment)):
        return []
    sources = list(_sources(reference, beam, seam))
    if not sources:
        return []
    seen = set(banned)
    scale = np.maximum(composer.ys[9:11], .05)
    def error(y):
        # Only the repeated-key and motion features of the first eleven
        # can change. The receiving row already paid its retrieval cost.
        return .75 * float(np.sum(np.square((y[9:11]-target[9:11])/scale))) / 16

    proposals = []
    probes = 0
    for source, path, grid, bar in sources:
        if probes >= 24:
            break
        outgoing = guard.outgoing(segments, path)
        carried, _ = flow.frontier(segments, path, index)
        for score, row in sorted(choices, key=lambda item:item[0]):
            if probes >= 24 or len(proposals) >= 12:
                break
            if (row['id'] in banned or is_fallback_mirror(row)
                    or any(row.get(k) for k in ('abac_style','bar_return','section_echo',
                                                'tap_route','touch_sweep','donor_blocks',
                                                'accent_motion','music_accent'))):
                continue
            opening, tail = _clock(row)
            if opening != grid or not tail:
                continue
            events = row['events']
            n = len(opening)
            pairs = _align(bar, events[:n])
            if not pairs or occupied_end(events[:n]) > 4:
                continue
            # Retain a genuinely different second bar. Neither a copy nor
            # an eight-beat global transform is a new answer.
            later = source['events'][len(_clock(source)[0]):]
            if tail == _clock(source)[1] and geometry_key(events[n:]) == geometry_key(later):
                continue
            for pose, label, credit in ((LEFT_RIGHT, 'left_right', 1.), (HALF_TURN, 'rotation_180', .42)):
                revised = _layout(bar, events, pairs, pose)
                if revised is None:
                    continue
                motif = fingerprint([(str(e['beat']), e['objects'], e['bpm']) for e in revised])
                identity = 'echo:' + fingerprint([index, reference, source['id'], seam, motif])
                if identity in seen:
                    continue
                seen.add(identity)
                probes += 1
                info = dict(segment=reference, source=source['id'], placement=label,
                            seam=bool(seam), attacks=n, matched=len(pairs))
                new = dict(row, id=identity, source_id=row.get('source_id', row['id']),
                           events=revised, motif=motif, section_echo=info, section_parent=row['id'])
                if not guard.fits(index, new, segment['bpm']):
                    continue
                head = guard.boundary(index, segment, new)[0]
                if outgoing and guard.join_cost(outgoing, head) is None:
                    continue
                if not _allowed(composer, index, segment, row, new):
                    continue
                if flow.join(carried, index, segment, new) > flow.join(carried, index, segment, row)+.25:
                    continue
                stats = metrics(revised, row['beats'])
                new.update(stats=stats, y=np.asarray(stats['vector'], dtype=np.float32),
                           where_geometry=geometry_key(revised))
                delta = error(new['y']) - error(row['y'])
                if music is not None:
                    delta += .35 * (music.cost(index, new) - music.cost(index, row))
                proposals.append((score+delta-credit*len(pairs)/n, row, new))
    if not proposals:
        return []
    risk = _risk_delta(composer, [(old, new) for _, old, new in proposals])
    ranked = [(score + max(0., float(r)), new)
              for (score, _, new), r in zip(proposals, risk, strict=True)]
    return sorted(ranked, key=lambda pair:pair[0])[:6]
