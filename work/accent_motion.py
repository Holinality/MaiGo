"""Draw brief two-hand responses to audible accents before beam selection."""
from fractions import Fraction

import numpy as np

from chart_schema_v3 import parse_object
from mct_v4_core import fingerprint, metrics, object_tail
from music_arrangement import _nearest
from phrase_dialogue import _allowed, _risk_delta, is_fallback_mirror
from when_what_where import geometry_key


def _patterns(plan, goals, times):
    """Match an entire detected group, or two isolated peaks around a dip."""
    for name, group in plan.groups:
        if group[0] < times[0]-.038 or group[-1] > times[-1]+.038:
            continue
        indices = tuple(_nearest(times, t, .038) for t in group)
        if (None not in indices and len(set(indices)) == len(group)
                and all(goals[i].group == name for i in indices)):
            yield name, indices
    previous = None
    for i, g in enumerate(goals):
        if g.group:
            previous = None
        elif (g.cue.strength >= .80 and g.target >= .80
              and ('transient' in g.cue.tags or 'ensemble_hit' in g.cue.tags)):
            if previous is not None and 2 <= i-previous <= 7:
                if any(goals[j].target <= .50 for j in range(previous+1, i)):
                    yield 'response', (previous, i)
            previous = i


def _window(row, segment, goals, times, patterns, each_target):
    events = row['events']
    source = segment.get('source_events')
    available = []
    release = -float('inf')
    for i, (event, g) in enumerate(zip(events, goals)):
        tokens = event['objects']
        available.append(not g.rapid and 'soften' not in g.guidance
                         and 'sustain' not in g.guidance and 'quiet' not in g.cue.tags
                         and g.cue.sustain < .62 and times[i] > release+.125
                         and 1 <= len(tokens) <= 2
                         and all(len(t) == 1 and t in '12345678' for t in tokens))
        for t in tokens:
            if '[' in t:
                bpm = event['bpm']
                dest = source[i].get('bpm', segment['bpm']) if source else segment['bpm']
                tail = object_tail(parse_object(t, bpm), bpm)
                release = max(release, times[i] + float(tail)*60/float(dest))
    each = sum(len(e['objects']) > 1 for e in events)
    for evidence, peaks in patterns:
        a, b = peaks[0], peaks[-1]
        if not 3 <= b-a+1 <= 8 or not all(available[a:b+1]):
            continue
        if any(not .125001 < times[j]-times[j-1] <= .480001 for j in range(a+1, b+1)):
            continue
        # The resolution of a group can be much quieter than its opening.
        # Only a real, unaccented peak may receive the two-hand gesture.
        eligible = [j for j in peaks if goals[j].cue.strength >= .70
                    and goals[j].target >= .80 and len(events[j]['objects']) == 1]
        if not eligible:
            continue
        focus = max(eligible, key=lambda j:(goals[j].guided_accent, goals[j].cue.strength))
        weak = [j for j in range(a, b+1) if len(events[j]['objects']) == 2
                and goals[j].target <= .50 and not goals[j].group]
        if weak:
            donor = min(weak, key=lambda j:goals[j].target)
        elif each+.5 < each_target*len(events):
            donor = None
        else:
            continue
        return a, b, evidence, peaks, focus, donor
    return None


def _draw(events, a, b, focus, donor, rising):
    """Follow each hand's own visits, one adjacent pad per visit.

    Meet at opposite sides on the selected hit. Reflect the path at the
    top and bottom so no arm ever has to cross the centre line.
    """
    hand = int(not rising)
    visits = [[], []]
    for i in range(a, b+1):
        if i == focus or (i != donor and len(events[i]['objects']) == 2):
            visits[0].append(i)
            visits[1].append(i)
        else:
            visits[hand].append(i)
            hand = 1-hand
    revised = list(events)
    for i in range(a, b+1):
        revised[i] = dict(events[i], objects=[])
    for side, indices in enumerate(visits):
        centre = indices.index(focus)
        for step, i in enumerate(indices):
            position = (1+centre-step if rising else 2+step-centre) % 6
            key = 1 + min(position, 6-position)
            revised[i]['objects'].append(str(9-key if side == 0 else key))
    return revised


def motion_choices(index, choices, composer, banned, target):
    """Offer at most four independent proposals. Never rewrite a selected row."""
    plan = getattr(composer, 'music_plan', None)
    guard = getattr(composer, 'tempo_guard', None)
    if (index is None or plan is None or guard is None or not choices
            or getattr(composer, 'hand_flow', None) is None or not hasattr(composer, 'game_version')):
        return choices
    segment = plan.segments[index]
    locked = segment.get('when_beats')
    source = segment.get('source_events')
    seen = set(banned)
    seen.update(row['id'] for _, row in choices)
    donors, added = set(), []
    trials = 0
    for score, row in sorted(choices, key=lambda pair:pair[0]):
        if len(donors) >= 24 or trials >= 12 or len(added) >= 4:
            break
        origin = row.get('source_id', row['id'])
        if (origin in donors or is_fallback_mirror(row) or row['id'] in banned
                or any(row.get(k) for k in ('accent_motion','music_accent','abac_style',
                                            'touch_sweep','tap_route','donor_blocks','bar_return'))):
            continue
        donors.add(origin)
        events = row['events']
        if len(events) < 3 or (source is not None and len(events) != len(source)):
            continue
        if locked is not None and tuple(Fraction(e['beat']) for e in events) != tuple(map(Fraction, locked)):
            continue
        goals = plan.goals(index, events)
        times = tuple(g.cue.seconds for g in goals)
        patterns = tuple(_patterns(plan, goals, times))
        if not patterns:
            continue
        window = _window(row, segment, goals, times, patterns, target[5])
        if window is None:
            continue
        a, b, evidence, peaks, focus, donor = window
        before = plan.cost(index, row)
        for rising in (True, False):
            if len(added) >= 4 or trials >= 12:
                break
            trials += 1
            revised = _draw(events, a, b, focus, donor, rising)
            # Fit donors can have unrelated native rhythms. Deduplicate on
            # the actual destination clock, independently of donor identity.
            signature = fingerprint([(round(t, 9), sorted(e['objects'])) for t, e in zip(times, revised)])
            identity = f'motion:{index}:{signature}'
            if identity in seen:
                continue
            seen.add(identity)
            motif = fingerprint([(str(e['beat']), e['objects'], e['bpm']) for e in revised])
            variant = dict(row, id=identity, source_id=origin, events=revised, motif=motif)
            if not guard.fits(index, variant, segment['bpm']):
                continue
            gain = before - plan.cost(index, variant)
            if gain < .10:
                continue
            stats = metrics(revised, row['beats'])
            variant.update(stats=stats, y=np.asarray(stats['vector'], dtype=np.float32))
            if not _allowed(composer, index, segment, row, variant):
                continue
            variant.update(where_geometry=geometry_key(revised), accent_motion=dict(
                evidence=evidence, peaks=list(peaks), focus=focus, focus_seconds=float(times[focus]),
                from_each=donor, start=a, end=b, direction='rise' if rising else 'fall',
                music_gain=round(float(gain), 4)))
            # The original shortlist paid 35% of music cost. The beam pays
            # the remaining 65%. Do not give a second reward for the rewrite.
            scale = np.maximum(composer.ys[:11], .05)
            def mismatch(y):
                return float(np.mean(np.square((y[:11]-target[:11])/scale)))
            extra = max(0., mismatch(variant['y']) - mismatch(row['y']))
            added.append((score-.35*gain+extra, row, variant))
    if not added:
        return choices
    risks = _risk_delta(composer, [(old, new) for _, old, new in added])
    return choices + [(cost+max(0., float(risk)), new)
                      for (cost, _, new), risk in zip(added, risks)]
