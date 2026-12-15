"""Local two-hand movement ranking for complete Simai phrase candidates.

The search compares contact schedules and does not decide export eligibility.
MaiMuriDX checks the complete chart independently.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from heapq import heappop, heappush
from itertools import groupby
import math

from chart_schema_v2 import note_timing
from chart_schema_v3 import parse_object


_SEAM_SECONDS = .65
_ROUTE_WIDTH = 5
_SEAM_CAP = 2.25
_CHORD_GAP_SECONDS = .42
LEGACY_POLICY = 'two_hand_contact_ranking_v1'
HAND_FLOW_POLICY = 'two_hand_contact_ranking_v2_carry'
PERFORMANCE_POLICY = 'two_hand_contact_ranking_v4_recovery'

# Soft ranking windows in real seconds, separate from the independent
# playability checks. The planner can still choose deliberate crossovers.
_RESTRIKE_SECONDS = .095
_PAIRED_RELEASE_SECONDS = .12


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
_CROSS_BODY = {pad: (.055 * max(0., pos.real), .055 * max(0., -pos.real))
               for pad, pos in _POSITION.items()}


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
def _object_contacts(text, bpm, performance=False):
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
            end = segments[-1]['end']
            if performance and segments[-1]['shape'] == 'w':
                # The checker moves both hands on WiFi, finishing on either
                # side of the central spoke (1w5 ends at D5 and D6).
                for pad in (end, end % 8 + 1):
                    contacts.append((wait, wait + duration, 'A' + button, 'D' + str(pad)))
            else:
                contacts.append((wait, wait + duration, 'A' + button, 'A' + str(end)))
        return tuple(contacts)

    key = next(key for key in _POSITION if obj['text'].startswith(key))
    hold = kind in ('hold', 'touch_hold')
    release = float(note_timing(obj['text'], bpm, allow_zero=True)[1]) if hold else 0.
    return ((0., release, key, key),)


def contacts(row, segment, *, performance=False):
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
            schedule = _object_contacts(token, float(event['bpm']), performance)
            for action, (start, end, first, last) in enumerate(schedule):
                result.append(Contact(round(when + start * beat_seconds, 6),
                                      round(when + end * beat_seconds, 6), first, last, action == 0))
    return tuple(sorted(result, key=lambda contact: contact.begin))


def _movement(previous, current, hand):
    # Either hand can cross the centre. Use a low reach penalty to choose a
    # natural default when both choices are equally useful.
    cross_body = _CROSS_BODY[current.start][hand]
    if previous is None:
        return cross_body
    return _travel(previous.end, current.start, current.begin - previous.release, cross_body)


def _travel(end, start, free, cross_body):
    if free >= _SEAM_SECONDS:
        return cross_body
    distance = _DISTANCE[end, start]
    overlap = min(.25, max(0., -free))
    # Contact locations and releases are more informative than adjacent lanes
    # alone: even a zero-distance tap can occupy the wrong hand during a Hold.
    occupied = .95 + 2.4 * overlap if overlap > 1e-6 else 0.
    reach = .14 * distance
    if free < .11:
        reach += distance * .5 * (1. - max(0., free) / .11)
    return cross_body + occupied + reach


def _recovery_pressure(end, start, free, both_attacks):
    """Extra cost for a forced same-hand restrike or a rushed wide reach."""
    if free < -1e-6 or free >= .24:
        return 0.
    if end == start:
        if both_attacks and free < _RESTRIKE_SECONDS:
            return .48 * (1. - free / _RESTRIKE_SECONDS)
        return 0.
    # Distances use the playfield radius as unit. Preserve adjacent streams;
    # a jump across the diameter needs more recovery than a two-key reach.
    distance = _DISTANCE[end, start]
    if distance <= 1.15:
        return 0.
    return min(.72, 4. * (distance - 1.15) * max(0., .045 + .085 * distance - free))


@lru_cache(maxsize=32768)
def _performance_reach(end, start, free, both_attacks, hand):
    # One hand should not chase a 16th stream simply because the next pad
    # is nearby. Release time includes Holds and Slide movements.
    rushed = (max(0., 1. - max(0.,free)/.115) if both_attacks else 0.)
    return (1.45*rushed + _travel(end, start, free, _CROSS_BODY[start][hand])
            + _recovery_pressure(end, start, free, both_attacks))


def _performance_move(previous, current, hand):
    if previous is None:
        return _CROSS_BODY[current.start][hand]
    # Cache a motion by relative recovery time. A repeated phrase or a
    # different beam prefix can reuse it even at another song timestamp.
    return _performance_reach(previous.end, current.start, current.begin - previous.release,
                              previous.attack and current.attack, hand)


def _independent_contacts(group):
    """An exact same-pad tap can share a Slide launch, including across seams."""
    launches = {c.start for c in group if not c.attack}
    if not launches:
        return group
    return tuple(c for c in group if not (
        c.attack and c.release == c.begin and (c.start in launches or 'A' + c.start in launches)))


def _arm_pressure(left, right):
    """Score hand order at known contact points, never guess curved paths."""
    if left is None or right is None:
        return 0.
    if not left.attack and not right.attack:
        gap = abs(left.release - right.release)
        if gap < _PAIRED_RELEASE_SECONDS and min(left.release, right.release) > max(left.begin, right.begin):
            reversed_by = _POSITION[left.end].real - _POSITION[right.end].real
            return .24 * max(0., reversed_by - .25) * (1. - gap / _PAIRED_RELEASE_SECONDS)
        return 0.
    # Simultaneous starts are already ranked by the paired attack cost.
    # After a Hold starts, reaching behind that arm still has a cost.
    if left.begin < right.begin and left.attack:
        remaining = left.release - right.begin
    elif right.begin < left.begin and right.attack:
        remaining = right.release - left.begin
    else:
        return 0.
    if remaining <= 0.:
        return 0.
    reversed_by = _POSITION[left.start].real - _POSITION[right.start].real
    return .30 * max(0., reversed_by - .25) * min(1., remaining / .08)


def _relative_timeline(timeline):
    if not timeline:
        return timeline
    t0 = timeline[0].begin
    if abs(t0) < 1e-9:
        return timeline
    return tuple(
        Contact(round(c.begin - t0, 9), round(c.release - t0, 9), c.start, c.end, c.attack)
        for c in timeline
    )


def route_effort(timeline, *, legacy=False, performance=False):
    """Try both hand labels and retain ongoing occupation in each route."""
    timeline = tuple(timeline)
    # Preserve the exact floating-point boundaries used by saved training scores.
    return _route_effort(_relative_timeline(timeline) if performance else timeline, legacy, performance)


def _later_contact(previous, current):
    if current is None or (previous is not None and previous.release>current.release):
        return previous
    return current


@lru_cache(maxsize=8192)
def _route_effort(timeline, legacy, performance=False):
    return _route_search(timeline, legacy, performance)


def _route_search(timeline, legacy, performance, trace=None):
    move = _performance_move if performance else _movement
    states = {(None, None): 0.}
    if trace is not None:
        history = []
    for _, coincident in groupby(timeline, key=lambda c: c.begin):
        group = tuple(coincident)
        if performance and len(group) > 1:
            group = _independent_contacts(group)
        # More than two independent contacts are a pressure signal. Exact
        # Touch/Slide area sharing is handled by the native checker.
        overload = .9 * max(0, len(group) - 2)
        if len(group) == 1:
            assignments = ((group[0], None), (None, group[0]))
        else:
            if performance and len(group) > 2:
                # A tap listed before a Hold must not hide its occupation.
                group = sorted(group, key=lambda c: c.release, reverse=True)
            a, b = group[:2]
            assignments = ((a, b), (b, a))
        best = {}
        if trace is not None:
            edges = {}
        for (left, right), cost in states.items():
            for a, b in assignments:
                candidate = cost + overload
                if a is not None:
                    candidate += move(left, a, 0)
                if b is not None:
                    candidate += move(right, b, 1)
                if a is not None and b is not None:
                    candidate += .12 * max(0., _POSITION[a.start].real - _POSITION[b.start].real)
                if performance:
                    candidate += _arm_pressure(a or left, b or right)
                # An expensive provisional tap with the occupied hand cannot
                # erase the Hold or Slide before its real release.
                hands = (a or left, b or right) if legacy else (_later_contact(left,a),_later_contact(right,b))
                if candidate < best.get(hands, math.inf):
                    best[hands] = candidate
                    if trace is not None:
                        edges[hands] = ((left, right), a, b, len(group), candidate - cost)
        states = dict(sorted(best.items(), key=lambda state: state[1])[:_ROUTE_WIDTH])
        if trace is not None:
            history.append(edges)
    if trace is not None:
        hands = min(states, key=states.get)
        for edges in reversed(history):
            edge = edges[hands]
            trace.append(edge)
            hands = edge[0]
        trace.reverse()
    return min(states.values())


def _pressure_events(trace, *, limit=5):
    counts = dict(occupied_hand=0, rapid_restrike=0, wide_reach=0, cross_hold=0,
                  crossed_slide_ends=0, excess_contacts=0)
    hotspots = []
    for (left, right), a, b, size, cost in trace:
        reasons = []
        if size > 2:
            reasons.append('excess_contacts')
        for previous, current in ((left, a), (right, b)):
            if previous is None or current is None:
                continue
            if previous.release > current.begin + 1e-6:
                reasons.append('occupied_hand')
            elif _recovery_pressure(previous.end, current.start, current.begin - previous.release,
                                    previous.attack and current.attack) > 1e-6:
                reasons.append('rapid_restrike' if previous.end == current.start else 'wide_reach')
        l, r = a or left, b or right
        if _arm_pressure(l, r) > 1e-6:
            reasons.append('crossed_slide_ends' if not l.attack and not r.attack else 'cross_hold')
        if reasons:
            # Count affected instants, even when both hands have the same risk.
            reasons = sorted(set(reasons))
            for reason in reasons:
                counts[reason] += 1
            hotspots.append(dict(start_seconds=(a or b).begin, cost=round(cost, 6), reasons=reasons))
    hotspots.sort(key=lambda item: -item['cost'])
    return dict(instants=len(trace), flagged_instants=len(hotspots), by_reason=counts, highest_pressure=hotspots[:limit])


def _performance_report(timeline, *, limit=5):
    """Report on the whole route, including contacts across phrase boundaries."""
    trace = []
    _route_search(timeline, legacy=False, performance=True, trace=trace)
    return _pressure_events(trace, limit=limit)


@lru_cache(maxsize=8192)
def _phrase_effort(timeline):
    # Mean effort can hide a single abrupt reach in an otherwise long stream.
    # Keep a bounded, separate ranking term. Do not change the published
    # ergonomic scale, or the labels used for earlier training objectives.
    trace = []
    effort = _route_search(timeline, False, True, trace=trace)
    risk = _pressure_events(trace)['by_reason']
    pressure = (6.*risk['occupied_hand'] + 4.*risk['rapid_restrike']
                + 2.5*risk['wide_reach'] + 4.*risk['cross_hold']
                + 9.*risk['crossed_slide_ends'] + 10.*risk['excess_contacts'])
    for (left,right),a,b,_,_ in trace:
        if a and b and a.attack and b.attack and a.start.isdigit() and b.start.isdigit():
            if _DISTANCE[a.start,b.start] < 1.:
                pressure += .85
        for previous, contact in ((left,a),(right,b)):
            if previous and contact and previous.attack and contact.attack:
                gap = contact.begin - previous.release
                if 0 <= gap < .10 and previous.end != contact.start:
                    pressure += 2.5
    return effort, pressure


class HandFlow:
    """Reuse contact schedules and prefix seams during both beam passes."""
    def __init__(self, *, legacy=False, performance=False):
        # Training weights and existing caches depend on the default policy.
        if legacy and performance:
            raise ValueError('Legacy and performance hand policies are mutually exclusive')
        self.legacy = legacy
        self.performance = performance
        self.profiles = {}
        self.peak_costs = {}
        self.joins = {}
        self.pressures = {}
        self.last_release = {}

    def phrase(self, index, segment, row):
        key = (index, row['id'])
        if key not in self.profiles:
            timeline = contacts(row, segment, performance=self.performance)
            if self.performance:
                effort, self.peak_costs[key] = _phrase_effort(_relative_timeline(timeline))
            else:
                effort = _route_effort(timeline, self.legacy, False)
            cost = min(1.35, 2. * effort / max(1, len(timeline)))
            self.profiles[key] = (timeline, cost)
            self.last_release[key]=max((c.release for c in timeline),default=-math.inf)
        return self.profiles[key]

    def selection_cost(self, index, segment, row):
        return self.phrase(index,segment,row)[1] + self.peak_costs.get((index,row['id']),0.)

    def fit_peak_penalty(self, index, segment, row):
        '''Keep a single improved seam from buying a much harder Fit burst.'''
        if not self.performance:
            return 0.
        self.phrase(index,segment,row)
        # A single wide reach costs 2.5. Further reaches or using a hand
        # before its release should outweigh ordinary differences in style.
        return 2. * max(0., self.peak_costs[index,row['id']] - 2.5)

    def pressure(self, index, segment, row):
        key = (index, row['id'])
        if key not in self.pressures:
            self.pressures[key] = measure_attacks(self.phrase(index, segment, row)[0])
        return self.pressures[key]

    def seam(self, previous_index, previous_segment, previous_row, index, segment, row):
        """Score a pair when the rest of its prefix is still unknown."""
        begin=segment['start_seconds']
        timeline=self.phrase(previous_index,previous_segment,previous_row)[0]
        end = segment.get('end_seconds', begin) if self.performance else begin
        tail=tuple(c for c in timeline if c.release>=begin-_SEAM_SECONDS and c.begin<=end+_SEAM_SECONDS)
        return self._score_join(tail,index,segment,row,extend=not self.legacy)

    def phrase_pair_cost(self, index, segments, previous, current):
        """Detect an extra forced reach hidden by the short seam window.

        At the downbeat the route search can otherwise choose a different
        leading hand for each half. Keep the short seam as a separate feature
        for older holds, and do not penalize intrinsic phrase costs twice.
        """
        if not self.performance or not previous or not current or index < 1:
            return 0.
        left = self.phrase(index-1,segments[index-1],previous)[0]
        right = self.phrase(index,segments[index],current)[0]
        if not left or not right or self.last_release[index-1,previous['id']] + _SEAM_SECONDS <= right[0].begin:
            return 0.
        together = tuple(sorted(left+right, key=lambda c:c.begin))
        peak = _phrase_effort(_relative_timeline(together))[1]
        intrinsic = self.peak_costs[index-1,previous['id']] + self.peak_costs[index,current['id']]
        return min(4., 1.5 * max(0., peak-intrinsic))

    def carry_cost(self, index, segment, row, following, openings):
        """Price loss of usable continuations before pruning a sustained phrase.

        The final join is scored separately on the actual prefix. Avoid a
        blanket penalty for holds and slides with several easy continuations.
        """
        if not self.performance or not openings:
            return 0.
        self.phrase(index, segment, row)
        if self.last_release[index, row['id']] <= following['start_seconds'] + 1e-6:
            return 0.
        costs = sorted(self.seam(index,segment,row,index+1,following,nxt) for nxt in openings)
        # Ignore ordinary movement and the hardest third of alternatives.
        usable = costs[:len(costs) - len(costs)//3]
        return sum(max(0., cost - .55) for cost in usable) / len(usable)

    def frontier(self, segments, path, index):
        """Collect all prior contacts that can reach the current phrase."""
        segment=segments[index];begin=segment['start_seconds']
        lower=begin-_SEAM_SECONDS;upper=segment.get('end_seconds',begin)+_SEAM_SECONDS
        carry=[];older=0;nearest=True
        for j in range(index-1,-1,-1):
            row=path[j]
            if not row:continue
            key=(j,row['id'])
            if self.last_release.get(key,math.inf)>=lower:
                timeline=self.phrase(j,segments[j],row)[0]
                visible=tuple(c for c in timeline if c.release>=lower and c.begin<=upper)
                carry.extend(visible)
                if not nearest:
                    older+=sum(c.release>=begin and c.release>c.begin for c in visible)
            nearest=False
        return tuple(sorted(carry,key=lambda contact:contact.begin)),older

    def join(self, tail, index, segment, row):
        """Score a real search frontier, including long actions from earlier phrases."""
        return self._score_join(tail,index,segment,row,extend=not self.legacy)

    def _score_join(self, tail, index, segment, row, *, extend):
        if not tail:return 0.
        key=(tail,index,row['id'],extend)
        if key not in self.joins:
            begin = segment['start_seconds']
            upper=begin+_SEAM_SECONDS
            if extend:
                upper=max(upper,max(c.release for c in tail)+_SEAM_SECONDS)
            right=self.phrase(index,segment,row)[0]
            head = tuple(c for c in right if c.begin <= upper)
            added = 0.
            if head:
                joined=tuple(sorted(tail+head,key=lambda contact:contact.begin))
                if self.performance:
                    # A costly release-to-attack at the join can disappear
                    # when the two phrases are evaluated independently.
                    full, left, right = (_phrase_effort(_relative_timeline(tl)) for tl in (joined, tail, head))
                    added = full[0]-left[0]-right[0]+.65*max(0.,full[1]-left[1]-right[1])
                else:
                    added=(_route_effort(joined, self.legacy, False)
                           - _route_effort(tail, self.legacy, False)
                           - _route_effort(head, self.legacy, False))
            self.joins[key] = min(_SEAM_CAP, max(0., added))
        return self.joins[key]

    def _path_scores(self, segments, path):
        previous=None
        pending=[];releases=[];active={};forward=True
        for index,row in enumerate(path):
            if not row:continue
            segment=segments[index]
            if previous is not None:
                if self.legacy:
                    yield index,self.seam(previous,segments[previous],path[previous],index,segment,row),0
                else:
                    begin=segment['start_seconds']
                    forward=forward and begin>=segments[previous]['start_seconds']
                    if forward:
                        lower=begin-_SEAM_SECONDS;upper=segment.get('end_seconds',begin)+_SEAM_SECONDS
                        while pending and pending[0][0]<=upper:
                            _,origin,order,contact=heappop(pending)
                            if contact.release>=lower:
                                active[origin,order]=contact
                                heappush(releases,(contact.release,origin,order))
                        while releases and releases[0][0]<lower:
                            _,origin,order=heappop(releases)
                            del active[origin,order]
                        visible=sorted((contact.begin,origin,order,contact)
                                       for (origin,order),contact in active.items() if contact.begin<=upper)
                        tail=tuple(contact for _,_,_,contact in visible)
                        older=sum(origin>-previous and contact.release>=begin and contact.release>contact.begin
                                  for _,origin,_,contact in visible)
                    else:
                        tail,older=self.frontier(segments,path,index)
                    yield index,self.join(tail,index,segment,row),older
            if not self.legacy and forward:
                timeline=self.phrase(index,segment,row)[0]
                for order,contact in enumerate(timeline):
                    # Equal-time contacts must keep the beam's order: later
                    # source phrases first, then the authored order within one.
                    heappush(pending,(contact.begin,-index,order,contact))
            previous=index

    def path_joins(self, segments, path):
        for index,cost,_ in self._path_scores(segments,path):
            yield index,cost

    def replacement_cost(self, segments, path, index, candidate):
        """Score the local hand-flow change for a physically screened replacement."""
        following=[]
        if self.performance:
            # A late Slide may start several phrases later. Include the full
            # lifetime of both candidates so removing it is also credited.
            through = max((contact.release for row in (path[index], candidate)
                           for contact in self.phrase(index, segments[index], row)[0]),
                          default=-math.inf) + _SEAM_SECONDS
        for j in range(index+1,len(path)):
            if path[j]:
                if self.performance and len(following) >= 2 and segments[j]['start_seconds'] > through:
                    continue
                following.append(j)
                if not self.performance and len(following)==2:break
        updated=list(path);updated[index]=candidate

        def effort(rows):
            local=self.selection_cost(index,segments[index],rows[index])
            for position in (index,*following):
                tail,_=self.frontier(segments,rows,position)
                local+=(2.6 if self.performance else 1.3)*self.join(tail,position,segments[position],rows[position])
            return local

        return effort(updated)-effort(path)

    def report(self, segments, path):
        active = [index for index, row in enumerate(path) if row]
        scores=list(self._path_scores(segments,path))
        costs=[cost for _,cost,_ in scores]
        expensive=sorted((item for item in scores if round(item[1],6)>0),key=lambda item:(-item[1],item[0]))[:5]
        hotspots=[]
        for index,cost,_ in expensive:
            timeline=self.phrase(index,segments[index],path[index])[0]
            hotspots.append(dict(segment_index=index,start_seconds=timeline[0].begin,cost=round(cost,6)))
        pressures = [self.pressure(index, segments[index], path[index]) for index in active]
        chords = [chord for pressure in pressures for chord in pressure.chords]
        left = sum(pressure.left for pressure in pressures)
        right = sum(pressure.right for pressure in pressures)
        result = {
            'policy': LEGACY_POLICY if self.legacy else HAND_FLOW_POLICY,
            'joins': len(costs),
            'mean_join_cost': round(sum(costs) / max(1, len(costs)), 6),
            'maximum_join_cost': round(max(costs, default=0.), 6),
            'joins_with_older_carry': sum(older>0 for _,_,older in scores),
            'highest_cost_joins': hotspots,
            'attack_distribution': {
                'left_contacts': left,
                'right_contacts': right,
                'right_share': round(right / (left + right), 6) if left + right else None,
                'chord_attacks': len(chords),
                'chord_share': round(len(chords) / max(1, sum(p.attacks for p in pressures)), 6),
                'chord_pairs_below_420ms': sum(b - a < _CHORD_GAP_SECONDS for a, b in zip(chords, chords[1:])),
            },
        }
        if self.performance:
            timeline = sorted((c for j in active for c in self.phrase(j, segments[j], path[j])[0]),
                              key=lambda c: c.begin)
            result['policy'] = PERFORMANCE_POLICY
            result['performance'] = _performance_report(timeline)
        return result
