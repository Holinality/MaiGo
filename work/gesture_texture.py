"""Soft, music-conditioned Fit/Audio ranking on the destination clock.

This compares complete candidate gestures. It neither changes notes nor
assigns hands. Contact occupancy and rapid EACH rules remain independent.
"""
from functools import lru_cache
from typing import NamedTuple


class _Hit(NamedTuple):
    power: float
    touch: bool
    outer: bool
    ring: str
    pads: tuple
    plain_chord: tuple


@lru_cache(maxsize=4096)
def _hit(tokens):
    # Only a BREAK on the head accents this instant. A BREAK on the end
    # of a Slide may be heard a full phrase later.
    pads = []
    touch = False
    outer = 0
    power = 0.
    plain = True
    ring = ''
    for token in tokens:
        if token[0] in 'ABCDE':
            touch = True
            if token[0] != 'C':
                pads.append(int(token[1]) - 1)
                if len(tokens) == 1 and 'h' not in token:
                    ring = token[0]
            continue
        outer += 1
        pads.append(int(token[0]) - 1)
        head_break = 'b' in token[1:3]
        hold = 'h' in token
        slide = '[' in token and not hold
        plain &= not (hold or slide)
        power = max(power, 1. if head_break else .64 if slide else .50 if hold
                    else .32 if 'x' in token else .12)
    if outer > 1:
        power = max(power, .84)
    if not touch and plain and outer == 1:
        ring = 'outer'
    chord = tuple(sorted(pads)) if outer > 1 and plain and not touch else ()
    return _Hit(power, touch, bool(outer), ring, tuple(pads), chord)


def gesture_power(objects):
    """Head accent of one candidate attack, excluding Slide tails."""
    return _hit(tuple(objects)).power


def _arc(pads):
    """A neighbouring walk, including a turn after two or more steps."""
    if len(pads) < 2:
        return False
    previous = turns = 0
    for i in range(1, len(pads)):
        step = (pads[i] - pads[i-1]) % 8
        if step not in (1, 7):
            return False
        if previous and step != previous:
            turns += 1
            if turns > 1 or i < 3 or len(pads) - i < 2:
                return False
        previous = step
    return True


def _coherent(pads):
    if _arc(pads):
        return True
    if len(pads) < 4:
        return False
    # Two hands can each trace a clean arc, even if adjacent attacks jump
    # between opposite sides. Also keep a mirrored answer to a moving arc.
    if _arc(pads[::2]) and _arc(pads[1::2]):
        return True
    half = len(pads) // 2
    return (len(pads) % 2 == 0 and _arc(pads[:half]) and
            all(a + b == 7 for a, b in zip(pads[:half], pads[half:])))


def _repetition(pads):
    n = len(pads)
    if n < 4 or _coherent(pads):
        return 0.
    scale = min(1., (n - 3) / 4.)
    width = len(set(pads))
    if width <= 2:
        return scale * (3. if width == 1 else 2.3)
    # Short changes of direction are normal. Repeated reversals without
    # a clear arc become more conspicuous when the same lanes dominate.
    steps = [((b - a + 4) % 8) - 4 for a, b in zip(pads, pads[1:])]
    turns = sum(a * b < 0 for a, b in zip(steps, steps[1:]))
    reversals = max(0., turns / (n - 2) - .28)
    return scale * (1.65 * reversals + (.55 if width == 3 else 0.))


def _connections(a, b, gap):
    if gap >= .24 or not (a.touch or b.touch):
        return 0.
    if a.touch == b.touch and a.ring == b.ring:
        return 0.
    # Do not treat a near-radial transition between rings as a jump.
    if any((x-y) % 8 in (0, 1, 7) for x in a.pads for y in b.pads):
        return 0.
    return (.50 if a.pads and b.pads else .16) * (1. - gap / .24)


@lru_cache(maxsize=1024)
def _contrast_pairs(times, weights, sustains):
    """Directed peak/response pairs shared by candidates on the same clock."""
    pairs = []
    # Protect both ends of a fast run, even when the pair itself is slower.
    # .125 s is the most conservative EACH recovery limit across levels.
    previous = 1.
    for i in range(1, len(times)):
        gap = times[i] - times[i-1]
        eligible = previous > .125001 and .125001 < gap <= .480001
        previous = gap
        if not eligible or (i+1 < len(times) and times[i+1] - times[i] <= .125001):
            continue
        peak, response = (i-1, i) if weights[i-1] > weights[i] else (i, i-1)
        # Use the same strong-attack threshold as MusicPlan.report and
        # exclude sustained cues on either side of the response.
        if not (weights[peak] >= .80 and weights[response] <= .50 and
                sustains[peak] < .62 and sustains[response] < .62):
            continue
        # A clear difference suffices. A stronger BREAK than necessary
        # buys no extra credit over an already articulate gesture.
        pairs.append((peak, response, min(.45, .6 * (weights[peak] - weights[response]))))
    return tuple(pairs)


def _contrast_gap(hits, peak, response, target):
    # A Touch cannot improve contrast over a plain tap. Allow a single
    # unaccented Slide or Hold to resolve the phrase without sounding heavy.
    soft = hits[response].power or .12
    if response == len(hits)-1 and soft in (.50, .64):
        soft = .32
    return min(.9, max(0., target - (hits[peak].power - soft)))


@lru_cache(maxsize=4096)
def _cost(groups, times, weights, sustains, chorus):
    hits = tuple(map(_hit, groups))
    # A 16th-note stream should not acquire extra demands merely because
    # the onset detector fires on each hit. Let the hand checks decide.
    accents = missed = touch = repetition = 0.
    run = chord_run = stationary = 0
    touches = 0
    n = len(hits)
    for i, h in enumerate(hits):
        gap = times[i] - times[i-1] if i else 1.
        next_gap = times[i+1] - times[i] if i+1 < n else 1.
        accent = max(0., (weights[i] - .60) * 2.5)
        if min(gap, next_gap) < .10:
            accent *= .25
        accents += accent
        missed += accent * max(0., .84 - h.power)
        if h.touch:
            touches += 1
            touch += (.45 if h.outer else .88) * accent
        if i:
            touch += _connections(hits[i-1], h, gap)
        # A static burst inside a wider gesture can be hidden by its
        # neighbours. Count these runs independently of the phrase width.
        if i and gap <= .48 and ((h.ring and h.ring == hits[i-1].ring and
                                  h.pads == hits[i-1].pads) or
                                 (h.touch and groups[i] == groups[i-1])):
            stationary += 1
            if stationary >= 3:
                repetition += .48
        else:
            stationary = 0
        if h.plain_chord and i and h.plain_chord == hits[i-1].plain_chord and gap <= .48:
            chord_run += 1
            if chord_run >= 2:
                repetition += .7
        else:
            chord_run = 0
        if i+1 < n and h.ring and h.ring == hits[i+1].ring and next_gap <= .48:
            continue
        if h.ring == 'outer':
            if i - run >= 3:
                repetition += _repetition([x.pads[0] for x in hits[run:i+1]])
        elif h.touch:
            length = i - run + 1
            arc = length >= 3 and _coherent([x.pads[0] for x in hits[run:i+1]])
            unsupported = sum(max(0., .6 - s) for s in sustains[run:i+1])
            touch += (.15 if arc else .52) * unsupported
            if length >= 3 and not arc:
                touch += .32 * (length - 2)
        run = i + 1

    # A loud chorus benefits from a response to musical accents. A quiet
    # chorus or a continuous melodic passage has no minimum note quota.
    expression = 1.4 * missed / max(1., accents)
    pairs = _contrast_pairs(times, weights, sustains) if accents else ()
    if pairs:
        # Compare the actual neighbours instead of crediting an unrelated
        # quiet tap elsewhere in the phrase. Do not double-charge the range.
        deficit = 0.
        for peak, response, target in pairs:
            deficit += _contrast_gap(hits, peak, response, target)
        expression += min(1., accents) * deficit / len(pairs)
    elif n >= 4 and accents and max(weights) - min(weights) > .30:
        power = [h.power for h in hits]
        expression += min(1., accents) * max(0., .45 - (max(power) - min(power)))
    if touches >= 3 and touches > n * .50:
        touch += .45 * max(0., .6 - sum(sustains) / n)
    return float(min(5.5, min(2.8, repetition) + min(3.6, touch) +
                     (1.45 if chorus else 1.) * expression))


def _groups(events, times, weights, sustains):
    if not len(events) == len(times) == len(weights) == len(sustains):
        raise ValueError('Gesture and acoustic evidence lengths differ')
    groups = []
    for event in events:
        objects = event['objects']
        if objects and isinstance(objects[0], dict):
            objects = [o['text'] for o in objects]
        groups.append(tuple(objects))
    return tuple(groups)


def accent_contrast(events, times, weights, sustains):
    """Explain local contrast on demand, without allocating reports during ranking."""
    groups = _groups(events, times, weights, sustains)
    hits = tuple(map(_hit, groups))
    pairs = _contrast_pairs(tuple(times), tuple(weights), tuple(sustains))
    return [dict(peak_seconds=float(times[p]), response_seconds=float(times[r]),
                 peak_power=hits[p].power, response_power=hits[r].power,
                 target_gap=float(goal), shortfall=float(_contrast_gap(hits, p, r, goal)))
            for p, r, goal in pairs]


def texture_cost(events, times, weights, sustains, chorus):
    """Return a bounded soft penalty. All four sequences share attack indices."""
    # Content keys keep variants with a shared donor ID independent. The
    # cache also distinguishes different destination tempos and accent maps.
    groups = _groups(events, times, weights, sustains)
    return _cost(groups, tuple(times), tuple(weights), tuple(sustains), bool(chorus))
