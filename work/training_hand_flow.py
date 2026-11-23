"""Derive geometry targets from the exact clock of cached Simai phrases."""
from collections import defaultdict
from fractions import Fraction
import re

_CONTROL_PREFIX = re.compile(r'^(?:\([^)]+\)|\{[^}]+\})*')
_CONTROL = re.compile(r'\(([^)]+)\)|\{([^}]+)\}')
_NOTE_COMPONENT = re.compile(r'\[[^\]]*\]|[1-8]')
_FOLLOW_SECONDS = Fraction(9, 20)
_BRIDGE_ATTACKS = 4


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
