"""Short configuration motifs used to rank complete Audio candidates."""

from fractions import Fraction
from functools import lru_cache

from when_what_where import geometry_key


@lru_cache(maxsize=8192)
def _motifs(events, min_attacks=4):
    timed_events = [(Fraction(beat), objects) for beat, objects in events]
    signatures = []
    for start in (0, 4):
        bar = [(beat - start, objects) for beat, objects in timed_events
               if start <= beat < start + 4]
        if len(bar) < min_attacks:
            # A sparse fragment and deliberate silence carry little style evidence.
            signatures.append(None)
            continue
        beats = tuple(beat for beat, _ in bar)
        layout = geometry_key([{'objects': objects} for _, objects in bar])
        signatures.append((beats, layout))
    return tuple(signatures)


def phrase_motifs(row, *, clock=None, min_attacks=4):
    if row is None:
        return None, None
    events = row['events']
    if clock is None:
        clock = tuple(event['beat'] for event in events)
    if len(clock) != len(events):
        return None, None
    return _motifs(tuple((beat, tuple(event['objects']))
                         for beat,event in zip(clock,events)), min_attacks)


def configuration_reuse_cost(motifs, recent, reference):
    """Allow callbacks to aligned music while discouraging consecutive tiling."""
    cost = 0.
    history = list(recent[-3:])
    for index, motif in enumerate(motifs):
        if motif is not None:
            echo = reference[index] if reference is not None else None
            copies = history.count(motif)
            if copies >= 2:
                cost += .65
            elif copies == 1 and motif != echo:
                cost += .18
            if echo is not None and motif != echo:
                # Keep a recognizable gesture when music reprises it with
                # syncopation or a different attack subdivision.
                cost += .12 if motif[1] == echo[1] else .30
        history = (history + [motif])[-3:]
    return cost
