"""Local two-hand movement ranking for complete Simai phrase candidates.

The search compares contact schedules and does not decide export eligibility.
MaiMuriDX checks the complete chart independently.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import groupby
import math

from chart_schema_v2 import note_timing
from chart_schema_v3 import parse_object


_SEAM_SECONDS = .65
_ROUTE_WIDTH = 5
_SEAM_CAP = 2.25
_CHORD_GAP_SECONDS = .42


def _coordinates():
    result = {'C': 0j}
    for button in range(1, 9):
        for prefix, radius, angle_offset in (('', 1.12, 0), ('A', .91, 0), ('B', .54, 0),
                                             ('D', 1., -22.5), ('E', .72, -22.5)):
            angle = math.radians(-67.5 + (button - 1) * 45 + angle_offset)
            result[f'{prefix}{button}'] = radius * complex(math.cos(angle), math.sin(angle))
    return result


_POSITION = _coordinates()
_DISTANCE = {(a, b): abs(x - y) for a, x in _POSITION.items() for b, y in _POSITION.items()}


@dataclass(frozen=True, slots=True)
class Contact:
    begin: float
    release: float
    start: str
    end: str
    attack: bool


@dataclass(frozen=True, slots=True)
class AttackPressure:
    left: int
    right: int
    attacks: int
    chords: tuple[float, ...]
    chord_burst: float

    def local_cost(self, target_each):
        # A difficulty/section can genuinely call for chords. Prefer spreading
        # them over the phrase instead of treating the target as a global cap.
        excess = max(0., len(self.chords) / max(1, self.attacks) - max(.25, target_each + .07))
        return 1.6 * self.chord_burst + 12. * excess**2

    def continuation_cost(self, recent):
        # Screen sides measure reach demand; players can cross or change hands.
        imbalance = self.right - self.left
        lateral = self.right + self.left
        last_chord = None
        for age, previous in enumerate(recent, 1):
            if previous is None:
                continue
            weight = .67**age
            imbalance += weight * (previous.right - previous.left)
            lateral += weight * (previous.right + previous.left)
            if last_chord is None and previous.chords:
                last_chord = previous.chords[-1]
        balance_cost = 4. * max(0., abs(imbalance) / max(6., lateral) - .17)**2
        boundary_cost = (1.6 * _chord_pressure(last_chord, self.chords[0])
                         if last_chord is not None and self.chords else 0.)
        return balance_cost + boundary_cost


def _chord_pressure(first, second):
    return max(0., 1. - (second - first) / _CHORD_GAP_SECONDS)**2


def measure_attacks(timeline):
    when = {time: {c.start for c in group if c.attack}
            for time, group in groupby(timeline, key=lambda c: c.begin)}
    when = {time: pads for time, pads in when.items() if pads}
    chords = tuple(time for time, pads in when.items() if len(pads) >= 2)
    sides = [_POSITION[pad].real for pads in when.values() for pad in pads]
    return AttackPressure(
        left=sum(x < -1e-6 for x in sides), right=sum(x > 1e-6 for x in sides),
        attacks=len(when), chords=chords,
        chord_burst=sum(_chord_pressure(a, b) for a, b in zip(chords, chords[1:])),
    )


@lru_cache(maxsize=8192)
def _object_contacts(text, bpm):
    """Convert attack, Hold, and Slide route endpoints to donor-relative beats."""
    obj = parse_object(text, bpm)
    kind = obj['kind']
    if kind == 'slide':
        button = str(obj['head'])
        contacts = [(0., 0., button, button)]
        for branch in obj['branches']:
            segments = branch['segments']
            signatures = [s['timing'] for s in segments if s['timing']]
            parts = [note_timing('[' + signature + ']', bpm) for signature in signatures]
            wait = float(parts[0][0])
            duration = sum(float(movement) for _, movement in parts)
            contacts.append((wait, wait + duration, 'A' + button, 'A' + str(segments[-1]['end'])))
        return tuple(contacts)

    key = next(key for key in _POSITION if obj['text'].startswith(key))
    hold = kind in ('hold', 'touch_hold')
    release = float(note_timing(obj['text'], bpm, allow_zero=True)[1]) if hold else 0.
    return ((0., release, key, key),)


def contacts(row, segment):
    """Use the same destination timing as render_fit/render_audio_path."""
    result = []
    source = segment.get('source_events')
    for index, event in enumerate(row['events']):
        if source is not None:
            clock = source[index]
            when, bpm = float(Fraction(clock['start'])), float(clock['bpm'])
        else:
            bpm = float(segment['bpm'])
            when = segment['start_seconds'] + float(Fraction(event['beat'])) * 60 / bpm
        beat_seconds = 60 / bpm
        for token in event['objects']:
            for action, (start, end, first, last) in enumerate(_object_contacts(token, float(event['bpm']))):
                result.append(Contact(round(when + start * beat_seconds, 6),
                                      round(when + end * beat_seconds, 6), first, last, action == 0))
    return tuple(sorted(result, key=lambda contact: contact.begin))


def _movement(previous, current, hand):
    # Either hand can cross the centre. Use a low reach penalty to choose a
    # natural default when both choices are equally useful.
    cross_body = max(0., _POSITION[current.start].real * (1 if hand == 0 else -1)) * .055
    if previous is None:
        return cross_body
    free = current.begin - previous.release
    if free >= _SEAM_SECONDS:
        return cross_body
    distance = _DISTANCE[previous.end, current.start]
    overlap = min(.25, max(0., -free))
    # Contact locations and releases are more informative than adjacent lanes
    # alone: even a zero-distance tap can occupy the wrong hand during a Hold.
    occupied = .95 + 2.4 * overlap if overlap > 1e-6 else 0.
    reach = .14 * distance
    if free < .11:
        reach += distance * .5 * (1. - max(0., free) / .11)
    return cross_body + occupied + reach


def route_effort(timeline):
    """Try both hand labels for singles and both permutations for chords."""
    states = {(None, None): 0.}
    for _, coincident in groupby(timeline, key=lambda c: c.begin):
        group = tuple(coincident)
        # More than two independent contacts are a pressure signal. Exact
        # Touch/Slide area sharing is handled by the native checker.
        overload = .9 * max(0, len(group) - 2)
        if len(group) == 1:
            assignments = ((group[0], None), (None, group[0]))
        else:
            a, b = group[:2]
            assignments = ((a, b), (b, a))
        best = {}
        for (left, right), cost in states.items():
            for a, b in assignments:
                candidate = cost + overload
                if a is not None:
                    candidate += _movement(left, a, 0)
                if b is not None:
                    candidate += _movement(right, b, 1)
                if a is not None and b is not None:
                    candidate += .12 * max(0., _POSITION[a.start].real - _POSITION[b.start].real)
                hands = (a or left, b or right)
                best[hands] = min(candidate, best.get(hands, math.inf))
        states = dict(sorted(best.items(), key=lambda state: state[1])[:_ROUTE_WIDTH])
    return min(states.values())


class HandFlow:
    """Reuse contact schedules and short seam evaluation during both beam passes."""
    def __init__(self):
        self.profiles = {}
        self.joins = {}
        self.pressures = {}

    def phrase(self, index, segment, row):
        key = (index, row['id'])
        if key not in self.profiles:
            timeline = contacts(row, segment)
            cost = min(1.35, 2. * route_effort(timeline) / max(1, len(timeline)))
            self.profiles[key] = (timeline, cost)
        return self.profiles[key]

    def pressure(self, index, segment, row):
        key = (index, row['id'])
        if key not in self.pressures:
            self.pressures[key] = measure_attacks(self.phrase(index, segment, row)[0])
        return self.pressures[key]

    def seam(self, previous_index, previous_segment, previous_row, index, segment, row):
        key = (previous_index, previous_row['id'], index, row['id'])
        if key not in self.joins:
            left = self.phrase(previous_index, previous_segment, previous_row)[0]
            right = self.phrase(index, segment, row)[0]
            begin = segment['start_seconds']
            lower, upper = begin - _SEAM_SECONDS, begin + _SEAM_SECONDS
            tail = tuple(c for c in left if c.release >= lower and c.begin <= upper)
            head = tuple(c for c in right if c.begin <= upper)
            added = 0.
            if tail and head:
                joined = sorted(tail + head, key=lambda contact: contact.begin)
                added = route_effort(joined) - route_effort(tail) - route_effort(head)
            self.joins[key] = min(_SEAM_CAP, max(0., added))
        return self.joins[key]

    def report(self, segments, path):
        active = [index for index, row in enumerate(path) if row]
        costs = [
            self.seam(i, segments[i], path[i], j, segments[j], path[j])
            for i, j in zip(active, active[1:])
        ]
        pressures = [self.pressure(index, segments[index], path[index]) for index in active]
        chords = [chord for pressure in pressures for chord in pressure.chords]
        left = sum(pressure.left for pressure in pressures)
        right = sum(pressure.right for pressure in pressures)
        return {
            'policy': 'two_hand_contact_ranking_v1',
            'joins': len(costs),
            'mean_join_cost': round(sum(costs) / max(1, len(costs)), 6),
            'maximum_join_cost': round(max(costs, default=0.), 6),
            'attack_distribution': {
                'left_contacts': left,
                'right_contacts': right,
                'right_share': round(right / (left + right), 6) if left + right else None,
                'chord_attacks': len(chords),
                'chord_share': round(len(chords) / max(1, sum(p.attacks for p in pressures)), 6),
                'chord_pairs_below_420ms': sum(b - a < _CHORD_GAP_SECONDS for a, b in zip(chords, chords[1:])),
            },
        }
