"""Derive geometry targets from the exact clock of cached Simai phrases."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import re

_CONTROL_PREFIX = re.compile(r'^(?:\([^)]+\)|\{[^}]+\})*')
_CONTROL = re.compile(r'\(([^)]+)\)|\{([^}]+)\}')
_NOTE_COMPONENT = re.compile(r'\[[^\]]*\]|[1-8]')
_FOLLOW_SECONDS = Fraction(9, 20)
_BRIDGE_ATTACKS = 4
_REACH_SECONDS = Fraction(9, 40)
_OUTER_TAP = re.compile(r'^[1-8][bx]*$')


@dataclass(frozen=True)
class ReachPair:
    position: int
    authored: int
    alternative: int
    extra_sectors: int
    prior_tokens: int
    free_keys: tuple[int, ...]
    held_key: int | None


@lru_cache(maxsize=8192)
def _contact_kind(text, bpm):
    if _OUTER_TAP.fullmatch(text):
        return 'tap', int(text[0]), Fraction(0)
    from chart_schema_v3 import parse_object
    from mct_v4_core import object_tail
    obj = parse_object(text, float(bpm))
    lifetime = object_tail(obj, float(bpm)) * 60 / bpm
    if obj['kind'] == 'hold' and lifetime:
        return 'hold', int(text[0]), lifetime
    return 'unknown', None, lifetime


def _timed_contacts(text, start):
    now = Fraction(start)
    bpm = Fraction(120)
    division = '4'
    cursor = 0
    for cell in text.split(','):
        prefix = _CONTROL_PREFIX.match(cell).end()
        for tempo, grid in _CONTROL.findall(cell[:prefix]):
            if tempo:
                bpm = Fraction(tempo)
            else:
                division = grid
        body = cell[prefix:]
        if body == 'E':
            break
        if body:
            offset = cursor + prefix
            notes = []
            for part in body.split('/'):
                kind, key, length = _contact_kind(part, bpm)
                notes.append((kind, key, length, offset))
                offset += len(part) + 1
            yield now, notes
        now += Fraction(division[1:]) if division.startswith('#') else Fraction(240) / bpm / Fraction(division)
        cursor += len(cell) + 1


def _reach_pairs(note, previous, held, number, previous_tokens):
    _, key, _, position = note
    _, previous_window, notes = previous
    held_key = None
    evidence = [(previous_window, item[3]) for item in notes]
    if len(held) == 1:
        _, held_key, held_window, held_position = held[0]
        evidence.append((held_window, held_position))
        free = tuple(item[1] for item in notes if item[0] == 'tap')
        # A held key established earlier does not identify which of two taps
        # before that Hold used the free hand. Use only the same active Hold
        # and a single recent free-hand contact.
        if (len(free) != 1 or free[0] == held_key or key == held_key
                or any(item[0] != 'tap' and (previous_window,item[3]) != (held_window,held_position)
                       for item in notes)):
            return []
    elif not held and len(notes) == 2 and all(item[0] == 'tap' for item in notes):
        free = (notes[0][1], notes[1][1])
        # Adjacent buttons can share a single hand. Two distinct contacts
        # alone are insufficient to infer both hands' locations.
        if min((free[0]-free[1])%8,(free[1]-free[0])%8) < 2:
            return []
    else:
        return []
    if any(window < number - 1 for window, _ in evidence):
        return []
    needed = max((previous_tokens - pos for window,pos in evidence if window < number), default=0)

    def reach(target):
        return min(min((target-other)%8,(other-target)%8) for other in free)

    authored = reach(key)
    if authored > 2:
        return []
    return [ReachPair(position,key,other,distance-authored,needed,free,held_key)
            for other in range(1,9) if other not in (key,held_key)
            for distance in [reach(other)] if distance >= 3 and distance-authored >= 2]


def _source_gap_occupations(chart, difficulty, starts):
    from pathlib import Path
    from chart_schema_v2 import field, read_text
    from chart_schema_v3 import parse_chart
    from sustain_context_v4 import build_actions
    text = read_text(Path(chart))
    first = Fraction(field(text,f'first_{difficulty}') or field(text,'first') or '0')
    later = [start for start in starts if start > first]
    if not later:
        return {}
    actions = build_actions(parse_chart(text,difficulty))
    return {start:max((release for onset,release,_,_ in actions if onset<start<release),default=start)
            for start in later}


class TempoExamples:
    """Rank safe choices on the actual cached clock, without changing authored notes."""
    def __init__(self):
        self.last = None
        self.recent = {}

    def start(self, record, continued):
        from tempo_playability import recovery_seconds
        if not continued:
            self.last = None
            self.recent = {}
        self.text = record['text']
        self.limit = recovery_seconds(record.get('level',13.5))
        self.marks = {}

    def mark(self, position, alternative, weight, prior=0):
        if position < 0 or position >= len(self.text) or self.text[position] == alternative:
            return
        # At most one label per decision, even inside a long stream.
        old = self.marks.get((position,alternative))
        if old is None or old[0] < weight or (old[0] == weight and old[1] > prior):
            self.marks[position,alternative] = weight,prior

    def visit(self, now, notes, number, previous_tokens):
        current = notes[0] if len(notes)==1 and notes[0][0]=='tap' else None
        comma = self.text.find(',',current[3]) if current else -1
        pads = {note[1]: note[3] for note in notes if note[0] in ('tap','hold')}
        if self.last is not None:
            at, window, previous_comma, start = self.last
            dt = float(now-at)
            if dt <= 0 or dt > .35 or window < number-1:
                self.recent = {}
            else:
                prior = previous_tokens-start if number != window else 0
                # Fast single Tap -> comma is preferred to introducing an
                # extra simultaneous object. Ignore true authored doubles.
                if dt <= self.limit*1.35:
                    weight = min(1.5, max(.1, (1.35-dt/self.limit)*2))
                    if current:
                        self.mark(comma,'/',weight,prior)
                    if window == number and previous_comma >= 0:
                        self.mark(previous_comma,'/',weight)
                if current:
                    for key,(run,origin,position) in self.recent.items():
                        # Penalise a counterfactual jack only where the human
                        # chart actually moved. Crossing a slice needs its keys.
                        if key == current[1] or origin < number-1:
                            continue
                        if dt <= self.limit*1.35 or run >= 2:
                            needed = previous_tokens-position if origin < number else 0
                            weight = min(1.5,max(.2,1.45-dt/self.limit+.35*min(2,run)))
                            self.mark(current[3],str(key),weight,needed)
        self.recent = {key:(n+1,origin,p) for key,pos in pads.items()
                       for n,origin,p in (self.recent.get(key,(0,number,pos)),)}
        self.last = now,number,comma,notes[0][3]

    def finish(self, record):
        record['tempo_examples'] = [(p,c,w,n) for (p,c),(w,n) in self.marks.items()]


def annotate_reach_pairs(records, *, check_source_gaps=False, tempo=False):
    """Conservative, D8-invariant negatives on the authored attack clock.

    The evidence is local and optional. Ambiguous ownership, unmatched prior
    windows and sustained Slide/Touch intervals contribute no supervision.
    """
    groups = defaultdict(list)
    for record in records:
        groups[record['chart'],record['difficulty']].append(record)
    for (chart,difficulty),group in groups.items():
        clock = TempoExamples() if tempo else None
        ordered=sorted(group,key=lambda item:Fraction(item['start']))
        starts=[Fraction(record['start']) for record in ordered]
        ends=[Fraction(record['end']) for record in ordered]
        gaps=[start for index,start in enumerate(starts) if index==0 or start!=ends[index-1]]
        gap_occupations=_source_gap_occupations(chart,difficulty,gaps) if check_source_gaps else {}
        previous = previous_end = uncertain_until = None
        holds = []
        previous_tokens = 0
        for number,(record,start,window_end) in enumerate(zip(ordered,starts,ends)):
            if start != previous_end:
                # A dropped slice can contain an active action absent from
                # the decoder's visible prefix. Do not label through its tail.
                occupied_through=max([gap_occupations.get(start,start),
                                      uncertain_until if uncertain_until is not None else start]
                                     + [release for release,_,_,_ in holds])
                uncertain_until=occupied_through if occupied_through>start else None
                previous = None
                holds = []
                previous_tokens = 0
            pairs = []
            if clock is not None:
                clock.start(record,start == previous_end)
            for now,notes in _timed_contacts(record['text'],start):
                if clock is not None:
                    clock.visit(now,notes,number,previous_tokens)
                holds = [entry for entry in holds if entry[0] > now]
                complex_lengths = [length for kind,_,length,_ in notes if kind == 'unknown']
                if complex_lengths:
                    complex_end = now + max(_REACH_SECONDS,*complex_lengths)
                    uncertain_until = max(uncertain_until,complex_end) if uncertain_until is not None else complex_end
                if (len(notes) == 1 and notes[0][0] == 'tap' and previous is not None
                        and 0 < now-previous[0] <= _REACH_SECONDS
                        and (uncertain_until is None or now >= uncertain_until)):
                    pairs.extend(_reach_pairs(notes[0],previous,holds,number,previous_tokens))
                # Do not use an attack that already needs more contacts than
                # the two-hand evidence can explain, even if a Hold releases
                # before the next attack.
                enough_hands = len({entry[1] for entry in holds} | {note[1] for note in notes}) <= 2
                holds.extend((now+length,key,number,pos) for kind,key,length,pos in notes if kind=='hold')
                previous = (now,number,notes) if enough_hands and not complex_lengths else None
            record['hand_reach_pairs'] = pairs
            if clock is not None:
                clock.finish(record)
            previous_end = window_end
            previous_tokens = len(record['text'])+1  # Encoded chart characters plus EOS.


def window_geometry(text, start, previous_attack=None):
    """Mark the physical keys in close attack groups and overlapping gestures.

    Indices are invariant under the length-preserving rotation/mirror transform.
    Multiple objects or a slide path still give geometry evidence at slower
    rates. BPM/division controls and duration-signature digits are never keys.
    """
    now = Fraction(start)
    last_attack = previous_attack
    bridge = _BRIDGE_ATTACKS if previous_attack is not None else 0
    bpm = Fraction(120)
    division = '4'
    cursor = 0
    positions = []
    boundary = []
    for cell in text.split(','):
        prefix = _CONTROL_PREFIX.match(cell).end()
        for tempo, grid in _CONTROL.findall(cell[:prefix]):
            if tempo:
                bpm = Fraction(tempo)
            else:
                division = grid
        body = cell[prefix:]
        if body == 'E':
            break
        if body:
            nearby = last_attack is not None and 0 < now - last_attack <= _FOLLOW_SECONDS
            keys = [cursor + prefix + match.start() for match in _NOTE_COMPONENT.finditer(body)
                    if len(match[0]) == 1]
            if nearby or len(keys) > 1:
                positions.extend(keys)
            if bridge and nearby:
                boundary.extend(keys)
                bridge -= 1
            else:
                bridge = 0
            last_attack = now
        now += Fraction(division[1:]) if division.startswith('#') else Fraction(240) / bpm / Fraction(division)
        cursor += len(cell) + 1
    return positions, boundary, last_attack


def annotate_windows(records):
    """Use only adjacent windows from the same song and difficulty."""
    groups = defaultdict(list)
    for record in records:
        groups[record['chart'], record['difficulty']].append(record)
    for group in groups.values():
        previous_end = None
        previous_attack = None
        for record in sorted(group, key=lambda item: Fraction(item['start'])):
            start = Fraction(record['start'])
            incoming = previous_attack if previous_end == start else None
            positions, boundary, previous_attack = window_geometry(record['text'], start, incoming)
            record['hand_flow_positions'] = positions
            record['hand_flow_boundary'] = boundary
            previous_end = Fraction(record['end'])
