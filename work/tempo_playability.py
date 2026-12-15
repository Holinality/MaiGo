"""Destination-clock constraints for authored and generated Simai gestures."""
from fractions import Fraction
from functools import lru_cache
import re


def recovery_seconds(level):
    """A design limit for EACH transitions, not a measurement of player skill."""
    return min(.125, max(.078, .100 - .012 * (float(level) - 13.5)))


def rapid(gap, level):
    return 0 < gap <= recovery_seconds(level) + 1e-6


def _pad(token):
    if isinstance(token, dict):
        token = token['text']
    return token[:2] if token[0] in 'ABDE' else token[0]


def conflict(left, right):
    if len(left) > 1 or len(right) > 1:
        return 'rapid_each'
    if _pad(left[0]) == _pad(right[0]):
        return 'rapid_repeat'
    return None


def _runs(actions, limit):
    """Track an anchored hand even if its partner changes pads or rests."""
    streaks = {}
    last = None
    for when, pads in actions:
        if last is None or when-last > 3.5 * limit:
            streaks = {}
        streaks = {pad: streaks.get(pad, 0)+1 for pad in pads}
        yield when, max(streaks.values(), default=0)
        last = when


def _pads(objects):
    return tuple(_pad(t) for t in objects)


def report(cells, level):
    active = [cell for cell in cells if cell['objects']]
    nearby = 0
    issues = []
    for a, b in zip(active, active[1:]):
        gap = float(Fraction(b['start']) - Fraction(a['start']))
        if rapid(gap, level):
            nearby += 1
            reason = conflict(a['objects'], b['objects'])
            if reason:
                issues.append(dict(reason=reason, start_seconds=round(float(Fraction(a['start'])), 6),
                                   gap_ms=round(gap * 1000, 3)))
    actions = [(float(Fraction(c['start'])), _pads(c['objects'])) for c in active]
    runs = list(_runs(actions, recovery_seconds(level) + 1e-6))
    for when, length in runs:
        if length == 4:
            issues.append(dict(reason='fixed_lane_streak', start_seconds=round(when, 6)))
    return dict(window_ms=round(1000*recovery_seconds(level), 3), rapid_pairs=nearby,
                longest_fixed_lane=max((n for _,n in runs),default=0), conflicts=issues)


@lru_cache(maxsize=8192)
def _beats(value):
    return float(Fraction(value))


def _fast_indices(times, threshold):
    return tuple(i for i in range(1, len(times)) if 0 < times[i]-times[i-1] <= threshold)


def _fits(events, indices, times, limit):
    if not all(conflict(events[i-1]['objects'], events[i]['objects']) is None for i in indices):
        return False
    actions = ((t, _pads(e['objects'])) for t,e in zip(times,events))
    return all(length < 4 for _,length in _runs(actions,limit))


def _repeat_cost(length, gap):
    if length < 2 or gap > .35:
        return 0.
    return (.85 if length == 2 else 3.5) * min(1., max(.2, (.38-gap)/.21))


def alternating_sweeps(events,times,limit):
    """Interleave two neighbouring Touch arcs on a compressed Fit grid.

    Each hand keeps its own ordered arc. Only propose variants for plain
    single Touches on one ring, never Hold, fireworks or slide movements.
    """
    start=0
    while start<len(events):
        group=events[start]['objects']
        if len(group)!=1 or not re.fullmatch('[ABDE][1-8]',group[0]):
            start+=1
            continue
        ring=group[0][0]
        stop=start+1
        while stop<len(events) and times[stop]-times[stop-1]<=2*limit:
            following=events[stop]['objects']
            if len(following)!=1 or not re.fullmatch(ring+'[1-8]',following[0]):
                break
            stop+=1
        run=[e['objects'][0] for e in events[start:stop]]
        size=len(run)
        if (size in (4,6,8) and len(set(run))==size and
                sum(times[j]-times[j-1]<=limit for j in range(start+1,stop))>=2):
            left,right=run[:size//2],run[size//2:]
            def direction(arc):
                return {(int(b[1])-int(a[1]))%8 for a,b in zip(arc,arc[1:])}
            if (direction(left),direction(right)) in (({1},{7}),({7},{1})):
                for first,second in ((left,right),(right,left)):
                    order=[pad for pair in zip(first,second) for pad in pair]
                    revised=list(events)
                    revised[start:stop]=[dict(e,objects=[pad]) for e,pad in zip(events[start:stop],order)]
                    yield revised, start, order
        start=stop


@lru_cache(maxsize=2048)
def _tap_orders(pads):
    """Route two alternating hands along the original multiset of outer pads."""
    def distance(a,b):
        gap = abs(int(a)-int(b))
        return min(gap,8-gap)

    # A strict split into two sorted arcs fails on bursts containing repeated
    # pads. Keep a bounded set of alternatives with different remaining keys.
    beam = [(0., (), tuple(sorted(pads)))]
    for i in range(len(pads)):
        options = {}
        for cost, order, remaining in beam:
            for pos, pad in enumerate(remaining):
                if pos and pad == remaining[pos-1]:
                    continue
                if order and pad == order[-1]:
                    continue
                if i >= 4 and order[-4] == order[-2] == pad:
                    continue
                step = distance(order[-2],pad) if i >= 2 else 1
                if step > 2:
                    continue
                # Prefer a continuous one-pad motion in each hand. Keep the
                # entry and exit close to the original phrase where possible.
                delta = (.85, 0., 4.)[step]
                if i == 0 or i == len(pads)-1:
                    delta += .25 * distance(pad,pads[i])
                if i >= 4 and order[-4] == pad:
                    delta += .35
                if order and distance(order[-1],pad)==1:
                    delta += .12
                route = order+(pad,)
                rest = remaining[:pos]+remaining[pos+1:]
                key = route[-4:], rest
                proposal = cost+delta,route,rest
                if key not in options or proposal < options[key]:
                    options[key] = proposal
        beam = sorted(options.values())[:32]
        if not beam:
            break
    return tuple(order for _,order,_ in beam if order != pads)[:6]


def alternating_taps(events,times,limit):
    """Only plain outer taps in one uninterrupted rapid burst may exchange lanes."""
    i = 0
    def plain(group):
        return len(group)==1 and re.fullmatch('[1-8]',group[0])
    while i<len(events):
        if not plain(events[i]['objects']):
            i += 1
            continue
        stop = i+1
        while (stop<len(events) and 0 < times[stop]-times[stop-1] <= limit
               and plain(events[stop]['objects'])):
            stop += 1
        if 4 <= stop-i <= 16:
            pads = tuple(e['objects'][0] for e in events[i:stop])
            for order in _tap_orders(pads):
                revised = list(events)
                revised[i:stop] = [dict(e,objects=[p]) for e,p in zip(events[i:stop],order)]
                yield revised, i, order
        i = stop


class TempoGuard:
    """Filter before the shortlist, and check actual joins after placement."""
    def __init__(self, segments, level):
        self.level = level
        self.segments = segments
        self.limit = recovery_seconds(level) + 1e-6
        self.by_start = {s['start_seconds']: i for i, s in enumerate(segments)}
        self.fixed = {}
        self.enter_single = set()
        self.leave_single = set()
        self.edges = {}
        self.fixed_ok = {}
        self.audio_ok = {}
        last = None
        for i, s in enumerate(segments):
            if 'source_events' in s:
                times = tuple(float(Fraction(e['start'])) for e in s['source_events'])
            elif 'when_beats' in s:
                times = self._audio_times(s, s['when_beats'])
            else:
                continue
            if not times:
                continue
            self.fixed[i] = (times, _fast_indices(times, self.limit))
            if last is not None and 0 < times[0] - last[1] <= self.limit:
                self.enter_single.add(i)
                self.leave_single.add(last[0])
            last = i, times[-1]

    @staticmethod
    def _audio_times(s, beats):
        return tuple(s['start_seconds'] + _beats(b) * 60 / s['bpm'] for b in beats)

    def fits(self, index, row, bpm):
        events = row['events']
        # The same donor and tempo may also be legal in a different phrase.
        # Check Audio's audible interval before consulting the shared cache.
        segment = self.segments[index]
        if 'note_start_seconds' in segment or 'audio_end_beat' in segment:
            from audio_activity import fits_audio_edges
            if not fits_audio_edges(segment, row):
                return False
        if index in self.fixed:
            key = index, row['id']
            cached = self.fixed_ok.get(key)
            if cached is not None:
                return cached
            times, indices = self.fixed[index]
            verdict = (len(events) == len(times) and
                       (index not in self.enter_single or len(events[0]['objects']) == 1) and
                       (index not in self.leave_single or len(events[-1]['objects']) == 1) and
                       _fits(events, indices, times, self.limit))
            self.fixed_ok[key] = verdict
            return verdict
        key = row['id'], bpm
        if key not in self.audio_ok:
            beats = tuple(_beats(e['beat']) for e in events)
            limit = self.limit*bpm/60
            self.audio_ok[key] = _fits(events, _fast_indices(beats, limit), beats, limit)
        return self.audio_ok[key]

    def sweep_choices(self,index,choices,flow,banned):
        if index not in self.fixed or len(self.fixed[index][1])<2:
            return choices
        from when_what_where import geometry_key
        times=self.fixed[index][0]
        segment=self.segments[index]
        added=[]
        for score,row in choices:
            if row.get('abac_style') or row.get('donor_blocks'):
                continue
            for events,start,order in alternating_sweeps(row['events'],times,self.limit):
                identity=f"sweep:{row['id']}:{start}:{''.join(order)}"
                if identity in banned:
                    continue
                # Only the ordering of the same plain Touch pads changes.
                # All duration, family, and outer motion metrics are invariant.
                variant=dict(row,id=identity,events=events,source_id=row.get('source_id',row['id']),
                             touch_sweep=dict(start=start,order=order),where_geometry=geometry_key(events))
                if (self.fits(index,variant,segment['bpm']) and
                        flow.selection_cost(index,segment,variant)+.2<flow.selection_cost(index,segment,row)):
                    added.append((score,variant))
        return choices+added

    def tap_choices(self,index,choices,composer,banned):
        """Offer a few easier Fit routes, before the independent candidate audit."""
        if index not in self.fixed or len(self.fixed[index][1]) < 3:
            return choices
        import numpy as np
        from difficulty_v041 import within
        from mct_v4_core import metrics
        from phrase_dialogue import _risk_delta, is_fallback_mirror
        from when_what_where import geometry_key
        segment = self.segments[index]
        times = self.fixed[index][0]
        flow = composer.hand_flow
        mapped = [(t-segment['start_seconds'])*segment['bpm']/60. for t in times]
        proposals = []
        seen = set()
        for score,row in choices:
            if (is_fallback_mirror(row) or row.get('abac_style') or row.get('donor_blocks')
                    or row.get('touch_sweep') or row.get('tap_route')):
                continue
            base = flow.selection_cost(index,segment,row)
            if base < 2.5:
                continue
            better = []
            for events,start,order in alternating_taps(row['events'],times,self.limit):
                identifier = f"taps:{row['id']}:{start}:{''.join(order)}"
                if identifier in banned:
                    continue
                variant = dict(row,id=identifier,events=events,source_id=row.get('source_id',row['id']),
                               tap_route=dict(start=start,order=order))
                if not self.fits(index,variant,segment['bpm']):
                    continue
                effort = flow.selection_cost(index,segment,variant)
                # Reordering one run can move a forced reach into a neighbouring
                # run. A new placement must clear the whole phrase's major
                # recovery penalties before competing with official layouts.
                if effort >= 2.5 or effort + 1. >= base:
                    continue
                if not within(variant,segment['bpm'],composer.strain_limits,mapped):
                    continue
                better.append((effort,variant))
            for effort,variant in sorted(better,key=lambda item:item[0])[:2]:
                geometry = geometry_key(variant['events'])
                if geometry in seen:
                    continue
                seen.add(geometry)
                proposals.append((score+effort,score,row,variant,geometry))
        if not proposals:
            return choices
        selected = sorted(proposals,key=lambda item:item[0])[:12]
        risks = _risk_delta(composer,[(row,v) for _,_,row,v,_ in selected])
        result = list(choices)
        for (_,score,row,v,geometry),risk in zip(selected,risks):
            stats = metrics(v['events'],row['beats'])
            v.update(stats=stats,y=np.asarray(stats['vector'],dtype=np.float32),where_geometry=geometry)
            result.append((score+max(0.,float(risk)),v))
        return result

    def boundary(self, index, segment, row):
        key = index, row['id']
        if key not in self.edges:
            times = (self.fixed[index][0] if index in self.fixed else
                     self._audio_times(segment, (e['beat'] for e in row['events'])))
            actions = tuple((t,_pads(e['objects'])) for t,e in zip(times,row['events']))
            cost = sum(_repeat_cost(n,t-times[i-1]) for i,(t,n) in enumerate(_runs(actions,self.limit)) if i)
            self.edges[key] = (actions[:3], actions[-3:], cost)
        return self.edges[key]

    def outgoing(self, segments, path):
        tail = ()
        for j in range(len(path)-1,-1,-1):
            if path[j]:
                tail = self.boundary(j,segments[j],path[j])[1] + tail
                if len(tail) >= 3:
                    break
        return tail[-3:]

    def rapid_join_penalty(self, index, effort):
        # A fast burst split by a barline has no extra recovery time. Price
        # severe hand-offs before pruning, retaining a legal fallback if no
        # easier placement survives. Leave the public hand score unchanged.
        if index not in self.enter_single:
            return 0.
        return 8. * max(0., effort - 1.) ** 2

    def join_cost(self, tail, head):
        gap = head[0][0] - tail[-1][0]
        if gap <= 0 or (gap <= self.limit and conflict(tail[-1][1],head[0][1])):
            return None
        if gap > 3.5*self.limit or not set(tail[-1][1]).intersection(head[0][1]):
            return 0.
        runs = list(_runs(tail+head,self.limit))[len(tail):]
        if any(n >= 4 for _,n in runs):
            return None
        return _repeat_cost(runs[0][1],gap)
