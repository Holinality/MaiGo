"""Score continuity across a planning cut using actual destination times.

This is a preference between complete candidates. The renderer and hand
solver retain control over timing and physical feasibility.
"""
from functools import lru_cache
from typing import NamedTuple


class Hit(NamedTuple):
    seconds: float
    kind: str
    pad: int | None
    quiet: bool
    strength: float
    change: float


@lru_cache(maxsize=4096)
def _stroke(tokens):
    if any(t[0] in 'ABCDE' for t in tokens):
        return 'touch', None
    if any('[' in t and 'h' not in t for t in tokens):
        return 'slide', None
    if any('h' in t for t in tokens):
        return 'hold', None
    if len(tokens) > 1:
        return 'each', None
    return 'tap', int(tokens[0][0])


def _edge(music, index, row, cut, width, entering):
    events = row['events']
    goals = music.goals(index,events)
    if len(events)<3 or len(goals)!=len(events):
        return ()
    a,b = (cut,cut+width) if entering else (cut-width,cut)
    return tuple(Hit(g.cue.seconds,*_stroke(tuple(e['objects'])),
                     'quiet' in g.cue.tags,g.cue.strength,g.cue.change)
                 for e,g in zip(events,goals) if a-1.e-6<=g.cue.seconds<b-1.e-6)


def _answer(left, right, beat):
    """Reward a revoiced four-beat answer only when both bars sound alike."""
    if len(left)!=len(right) or not 3<=len(left)<=8:
        return 0.
    pairs=list(zip(left,right))
    if (any(abs(b.seconds-a.seconds-4*beat)>.035 or a.quiet or b.quiet for a,b in pairs)
            or sum(min(a.strength,b.strength)>=.50 for a,b in pairs)<2
            or sum(abs(a.strength-b.strength) for a,b in pairs)>.18*len(pairs)):
        return 0.
    overlap = sum(a.kind==b.kind for a,b in pairs)/len(pairs)
    if overlap<.5:
        return .35
    # Compare outer gestures at matching attacks. Keep the remaining
    # cadence free. Copying all the same taps never earns a mirror bonus.
    pads = [(a.pad,b.pad) for a,b in pairs if a.pad and b.pad]
    if len(pads)>=3 and all(x==y for x,y in pads):
        return 0.
    credit = .65 * overlap
    if len(pads)>=3:
        if all(x+y==9 for x,y in pads):
            credit += .65
        elif all(abs(x-y)==4 for x,y in pads):
            credit += .25
    return -credit


@lru_cache(maxsize=8192)
def _join(left,right,beat):
    if min(len(left),len(right))<3:
        return 0.
    a,b = left[-1],right[0]
    gap = b.seconds-a.seconds
    # Rests, new instrumental entrances and changes of pulse can call
    # for a fresh gesture even within one labelled verse.
    if (not 0 < gap <= 1.16*beat or a.quiet or b.quiet or
            b.strength>=.84 and (b.change>=.8 or b.strength-a.strength>.35)):
        return 0.
    answer = _answer(left,right,beat)
    steps = [a.seconds-left[-2].seconds,gap,right[1].seconds-b.seconds]
    if min(steps)<=0 or max(steps)>min(steps)*1.30:
        return answer
    kinds = tuple(item.kind for item in left[-3:]+right[:3])
    # A connecting attack or a shared family softens a texture change.
    cost = 0.
    if kinds[2]!=kinds[3]:
        shared = set(kinds[:3]).intersection(kinds[3:])
        cost = .15 if shared else .72
        if not shared and 'touch' in kinds[2:4]:
            cost += .24
    if kinds[1:5] == ('tap',)*4:
        x,y,z,w = (item.pad for item in (*left[-2:],*right[:2]))
        lead,step,out = (y-x)%8,(z-y)%8,(w-z)%8
        if lead in (1,7) and out==lead:
            cost += -.28 if step==lead else .30 if step in (0,3,4,5) else 0.
        elif step==0 and lead and out:
            cost += .18
    return cost+answer


def prepare_join(music, index, segments, choices):
    """Build one edge descriptor per candidate and reuse it across the beam."""
    if not index or not choices or not hasattr(music,'goals'):
        return None
    seg,prior = segments[index],segments[index-1]
    beat = 60./seg['bpm']
    cut = seg['start_seconds']
    if (prior.get('silence') or prior.get('semantic_label')!=seg.get('semantic_label')
            or any(abs(s['start_seconds']-cut)<=1.5*beat for s in music.sections)):
        return None
    openings = {row['id']:_edge(music,index,row,cut,4*beat,True) for _,row in choices}
    endings = {}

    def costs(previous):
        if not previous:
            return {}
        key = previous['id']
        if key not in endings:
            ending = _edge(music,index-1,previous,cut,4*beat,False)
            endings[key] = {k:_join(ending,v,beat) for k,v in openings.items()}
        return endings[key]
    return costs


def _shared_pulse(timeline, start, beat):
    """Look for a repeated accent contour independent of any chart positions."""
    # Compare eight half-beat bins in consecutive bars. Ignore isolated
    # coincidences and quiet backgrounds even if their cosines are high.
    from bisect import bisect_left
    from math import sqrt
    peaks = timeline.landmarks
    step = beat/2
    tolerance = min(.055, .38*step)
    bins = [0.]*16
    j = bisect_left(peaks,start-tolerance,key=lambda p:p.seconds)
    for k in range(j,len(peaks)):
        p = peaks[k]
        if p.seconds>start+15*step+tolerance:
            break
        pos = round((p.seconds-start)/step)
        if 0<=pos<16 and abs(p.seconds-start-pos*step)<=tolerance:
            bins[pos] = max(bins[pos],p.strength)
    left,right = bins[:8],bins[8:]
    if sum(min(x,y)>=.40 for x,y in zip(left,right)) < 2:
        return 0.
    similarity = sum(x*y for x,y in zip(left,right))/sqrt(
        sum(x*x for x in left)*sum(y*y for y in right))
    return max(0.,min(1.,(similarity-.65)/.25))


def _response(music,index,row,start,beat):
    """Prefer a recognizable call with room for a different last gesture."""
    cut = start+4*beat
    a = _edge(music,index,row,cut,4*beat,False)
    b = _edge(music,index,row,cut,4*beat,True)
    if min(len(a),len(b))<3 or any(h.quiet for h in a+b):
        return 0.
    if sum(h.kind=='touch' for h in a+b) > .3*(len(a)+len(b)):
        return 0.
    pairs = [(x,y) for x in a for y in b if abs(y.seconds-x.seconds-4*beat)<.035]
    if len(pairs)<3:
        return 0.
    shared = [(x,y) for x,y in pairs if x.kind==y.kind]
    aligned = len(shared)/max(len(a),len(b))
    if aligned<.50:
        return 0.
    taps = [(x.pad,y.pad) for x,y in shared if x.pad and y.pad]
    if len(taps)>=3 and all(x==y for x,y in taps):
        return 0.
    # A single reflection can express an echo. A changed cadence may
    # leave the last step outside that reflection.
    opening = taps[:-1] if len(taps)>=4 else taps
    echo = 0.
    if len(opening)>=3:
        if all(x+y==9 for x,y in opening):
            echo = .65
        elif all(abs(x-y)==4 for x,y in opening):
            echo = .28
    return -1.2*aligned**2-echo


def pulse_costs(music,index,segment,choices):
    """Free Audio only. Never press a specific rhythm onto a supplied clock."""
    if (not hasattr(music,'timeline') or 'source_events' in segment or
            'when_beats' in segment or segment.get('silence')):
        return {}
    start = segment['start_seconds']
    beat = 60./segment['bpm']
    if (segment['end_seconds']-start<7.9*beat or
            any(start+.5*beat < s['start_seconds'] < start+7.5*beat for s in music.sections)):
        return {}
    weight = _shared_pulse(music.timeline,start,beat)
    if not weight:
        return {}
    return {r['id']:weight*_response(music,index,r,start,beat)
            for _,r in choices if not r.get('abac_style')}
