"""Write a score for whole musical sections before retrieving local gestures.

A section, a musical line and a retrieval block have independent boundaries.
The score is built from timing, sound and predicted statistics only. No Fit
keys, candidate rows or hand assignments exist at this stage.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction

import numpy as np


def _clock(segments):
    """Continuous beat -> seconds map, including tempo changes inside Fit."""
    knots = []
    for s in segments:
        if s.get('cells'):
            for cell in s['cells']:
                bpm = float(cell['bpm'])
                if not knots or bpm != knots[-1][2]:
                    knots.append((float(Fraction(cell['beat'])),float(Fraction(cell['start'])),bpm))
        else:
            knots.append((float(s['begin_beat']),s['start_seconds'],s['bpm']))
    beats, times, rates = zip(*knots)
    def seconds(b):
        i = max(0,bisect_right(beats,b)-1)
        return times[i]+(b-beats[i])*60/rates[i]
    def beat(t):
        i = max(0,bisect_right(times,t)-1)
        return beats[i]+(t-times[i])*rates[i]/60
    return seconds,beat


@dataclass(frozen=True)
class Line:
    section: int
    label: str
    start: float
    end: float
    energy: float
    drum: float
    sustain: float
    focus: float | None
    direction: str
    gesture: str
    reference: int | None


def _lines(a,b,seconds,beat,envelope,rate,peaks,times):
    """Segment a section by placing breaths at supported musical changes.

    Optimize all cuts jointly. The first and last boundaries belong to the
    audio analyzer. Interior cuts follow the section's own meter and may
    occur inside an eight-beat retrieval block.
    """
    start,end = beat(a),beat(b)
    if end-start<12 or b-a<5:
        return [a,b]
    points = [a]+[seconds(k) for k in range(round(start)+2,round(end),2)
                  if start+1<k<end-1]+[b]
    scores = [0.]*len(points)
    for j,t in enumerate(points[1:-1],1):
        span = min(.55,(points[j+1]-points[j-1])*.34)
        left,mid,right = [max(0,round(v*rate)) for v in (t-span,t,t+span)]
        x,y=envelope[left:mid],envelope[mid:right]
        if not len(x) or not len(y):
            continue
        drop = abs(float(x.mean()-y.mean()))
        k=bisect_left(times,t-.065)
        up=peaks[k] if k<len(times) and times[k]<t+.085 else None
        gap=min(1.,(t-times[k-1])/max(.1,span)) if k else 0.
        attack = up.strength if up else 0.
        change = min(1.,up.change) if up else 0.
        scores[j] = .55*min(1.,3*drop)+.35*gap*attack+.25*change*attack
    cost=[0.]+[float('inf')]*(len(points)-1)
    prior=[0]*len(points)
    for j in range(1,len(points)):
        for i in range(j-1,-1,-1):
            beats = beat(points[j])-beat(points[i])
            duration = points[j]-points[i]
            if beats>32 or duration>13:
                break
            if beats<6 or duration<1.85:
                continue
            # A weak boundary cannot buy several arbitrarily short lines.
            value=cost[i]+.56+.26*((beats-16)/10)**2+.20*((duration-5.8)/4)**2-scores[j]
            if value<cost[j]:
                cost[j],prior[j]=value,i
    ends=[b]
    j=len(points)-1
    while j:
        j=prior[j]
        ends.append(points[j])
    return ends[::-1]


def _signature(audio, evidence, rate, a, b):
    """Accent contour and pitch movement, independent of chart timing."""
    lo,hi=max(0,round(a*rate)),min(len(audio),round(b*rate))
    if hi-lo<32 or np.median(audio[lo:hi,77])<.03:
        return None
    chroma=np.array([x.mean(axis=0) for x in np.array_split(audio[lo:hi,64:76],8)])
    chroma-=chroma.mean(axis=1,keepdims=True)
    pulse=np.array([x.max() for x in np.array_split(evidence[lo:hi],16)])
    pulse=np.maximum(0.,pulse-.5*np.median(pulse))
    if (np.linalg.norm(np.diff(chroma,axis=0))<1.e-5 or np.ptp(pulse)<.08
            or not np.isfinite(chroma).all() or not np.isfinite(pulse).all()):
        return None
    return chroma.ravel()/np.linalg.norm(chroma),pulse/np.linalg.norm(pulse)


def _affinity(left,right):
    if left is None or right is None:
        return 0.
    melody,accent=map(float,(left[0]@right[0],left[1]@right[1]))
    return .55*melody+.45*accent if melody>.34 and accent>.62 else 0.


def _overlap(a,b,x,y):
    return max(0.,min(b,y)-max(a,x))


def _spans(music,segments):
    """Split structural labels at sustained silence. No filling across rests."""
    timeline=music.timeline
    rests=timeline.report().get('rests',[])
    rests=[(a,b) for a,b in rests if b-a>=.75]
    start,end=segments[0]['start_seconds'],segments[-1]['end_seconds']
    for sec in music.sections or [dict(start_seconds=start,end_seconds=end,label='unknown')]:
        a,b=max(0.,start,sec['start_seconds']),min(end,sec['end_seconds'])
        if b<=a or sec.get('label') in ('start','end','break'):
            continue
        cursor=a
        for left,right in rests:
            if left>=b:
                break
            if right<=cursor:
                continue
            if left>cursor:
                yield cursor,left,sec['label']
            cursor=max(cursor,right)
        if b>cursor:
            yield cursor,b,sec['label']


def _gesture(sustain,drum,shape):
    # One main gesture for the line. The same sound can keep its gesture
    # while density and articulation move toward the real crest.
    slides,holds,touch,each=shape[2:6]
    return max({'trace':2.1*slides+.38*sustain,'anchor':1.5*holds+.42*sustain,
                'pulse':.20+.38*drum,'paired':1.1*each+.18*drum,
                'ornament':touch+.25*sustain}.items(),
               key=lambda x:x[1])[0]


def _arrange(audio,music,segments,predicted):
    timeline=music.timeline
    rate=timeline.rate
    seconds,beat=_clock(segments)
    peaks=timeline.landmarks
    times=[p.seconds for p in peaks]
    labels=[]
    lines=[]
    signatures=[]
    centres=[]
    for a,b,label in _spans(music,segments):
        left=bisect_left(times,a)
        right=bisect_left(times,b)
        if right-left<3 or beat(b)-beat(a)<8:
            continue
        edges=_lines(a,b,seconds,beat,timeline.envelope,rate,peaks,times)
        windows=[i for i,s in enumerate(segments) if i in predicted and
                 _overlap(a,b,s['start_seconds'],s['end_seconds'])>0]
        if not windows:
            continue
        rows=[]
        for x,y in zip(edges,edges[1:]):
            weights=[_overlap(x,y,segments[i]['start_seconds'],segments[i]['end_seconds']) for i in windows]
            if not sum(weights):
                continue
            shape=np.average([predicted[i] for i in windows],axis=0,weights=weights)
            sounds=peaks[bisect_left(times,x):bisect_left(times,y)]
            accents=[p for p in sounds if p.strength>=.75 and 'soften' not in music._intents(p.seconds)]
            focus=max(accents,key=lambda p:p.strength+.10*('ensemble_hit' in p.tags),default=None)
            drum=sum(p.drum for p in sounds)/max(1,len(sounds))
            sustain=sum(p.sustain for p in sounds)/max(1,len(sounds))
            energy=sum(p.strength for p in sounds)/max(y-x,.1)
            rows.append((x,y,shape,energy,drum,sustain,focus))
        if not rows:
            continue
        section_id=len(labels)
        crest=max(range(len(rows)),key=lambda j:rows[j][3])
        centre=np.average([r[2] for r in rows],axis=0,weights=[r[1]-r[0] for r in rows])
        labels.append(dict(start=a,end=b,label=label,crest=rows[crest][0],first_line=len(lines),
                           count=len(rows)))
        for j,(x,y,shape,energy,drum,sustain,focus) in enumerate(rows):
            sig=_signature(audio,timeline.onsets,rate,x,y)
            best=.69
            ref=None
            for k in range(len(lines)-1,-1,-1):
                other=lines[k]
                if label!=other.label or abs((y-x)/(other.end-other.start)-1)>.20:
                    continue
                similarity=_affinity(sig,signatures[k])
                if similarity>best:
                    best,ref=similarity,k
            if j==crest and len(rows)>1:
                role='crest'
            elif j==0:
                role='response' if ref is not None else 'opening'
            elif j==len(rows)-1:
                role='cadence'
            elif ref is not None:
                role='response'
            else:
                role='build' if j<crest else 'release'
            gesture=lines[ref].gesture if ref is not None else _gesture(sustain,drum,shape)
            lines.append(Line(section_id,label,x,y,energy,drum,sustain,
                              focus.seconds if focus else None,role,gesture,ref))
            signatures.append(sig)
            profile=.66*shape+.34*centre
            if ref is not None:
                profile=.68*profile+.32*centres[ref]
            centres.append(profile)
    return labels,lines,centres


def _project(target,profile,role,fixed):
    """Keep physical load and user clocks separate from the planned colour."""
    out=target.copy()
    # Share a palette across a line. Preserve local dynamics and sparse
    # Touch passages. Do not spread a Touch interlude across an entire verse.
    for k,mix in ((2,.52),(3,.52),(4,.32),(5,.36),(8,.36),(9,.32),(10,.32)):
        value=(1-mix)*target[k]+mix*profile[k]
        if k==4:
            value=min(value,target[k]+.025)
        out[k]=np.clip(value,0.,1.)
    if not fixed:
        shift=np.clip(.38*(profile[0]-target[0]),-.12,.12)
        out[0]=max(0.,target[0]+shift)
        out[1]=max(out[0],target[1]+shift)
    if role.gesture=='trace':
        out[2]=min(1.,out[2]+.018)
    elif role.gesture=='anchor':
        out[3]=min(1.,out[3]+.02)
    elif role.gesture=='paired':
        # Shift emphasis to the supported peaks rather than increasing
        # the number of simultaneous contacts on a fast passage.
        out[8]=min(1.,out[8]+.009)
    if role.direction=='crest' and role.focus is not None:
        out[8]=min(1.,out[8]+.018)
    elif role.direction=='response':
        # Let the referenced phrase speak again without copying its clock.
        out[2:4]=np.clip(.8*out[2:4]+.2*profile[2:4],0.,1.)
    elif role.direction in ('release','cadence') and role.sustain>role.drum:
        # On a ringing decay, favour holding or tracing the sound over a
        # new simultaneous attack. Leave percussive endings alone.
        k=2 if role.gesture=='trace' else 3
        shift=min(.027,.08*(role.sustain-role.drum))
        out[k]=min(1.,out[k]+shift)
        out[5]=max(0.,out[5]-shift)
    elif role.direction=='build' and role.focus is not None:
        out[8]=min(1.,out[8]+.009)
    return out


class SectionPlan:
    """One immutable musical decision per passage, reusable across search branches."""
    def __init__(self,sections,lines,targets,parts,answers):
        self.sections=sections
        self.lines=lines
        self.targets=targets
        self.parts=parts
        self.answers=answers

    def transition(self,index,cut,beat):
        if index not in self.parts or index-1 not in self.parts:
            return 0.
        before=self.lines[self.parts[index-1]]
        after=self.lines[self.parts[index]]
        if before.section!=after.section:
            return 0.
        if before is after:
            return 1.
        # Allow a real cadence to change the movement. If it falls away
        # from this particular cut, keep the same gesture through the cut.
        return min(1.,abs(after.start-cut)/(1.5*beat))

    def report(self):
        from dataclasses import asdict
        return dict(policy='section-first-v1',sections=self.sections,
                    lines=[asdict(line) for line in self.lines],
                    blocks=[dict(index=i,line=k,answer=self.answers.get(i))
                            for i,k in self.parts.items()])


def build_plan(composer,audio,segments):
    music=composer.music_plan
    if not segments:
        return SectionPlan([],[],{},{},{})
    # Freeze every base prediction before reading any bank rows. Re-entry
    # during prefix search must never condition a target on an earlier pick.
    raw={i:composer.target(audio,s['start_seconds'],s['end_seconds'],s['bpm'])
         for i,s in enumerate(segments) if not s.get('silence') and
         s.get('source_events')!=[] and s['end_seconds']>s['start_seconds']}
    sections,lines,centres=_arrange(audio,music,segments,raw)
    targets={}
    parts={}
    fixed=getattr(composer,'planning_mode',None)=='locked-when'
    for i,target in raw.items():
        seg=segments[i]
        a,b=seg['start_seconds'],seg['end_seconds']
        edges=[(_overlap(a,b,line.start,line.end),j) for j,line in enumerate(lines)
               if line.start<b and line.end>a]
        if not edges or sum(n for n,_ in edges)<.65*(b-a):
            continue
        _,lead=max(edges)
        parts[i]=lead
        # This block can include the end of one sentence and the pickup
        # of the next. Preserve both, even if the earlier part is shorter.
        views=[_project(target,centres[j],lines[j],fixed or 'source_events' in seg)
               for _,j in edges]
        targets[a]=np.average(views,axis=0,weights=[n for n,_ in edges]).astype(target.dtype)
        spacing=getattr(composer,'touch_targets',{}).get(a)
        if spacing:
            targets[a][4]=min(targets[a][4],spacing['target'])

    answers={}
    openings={}
    for i,idx in parts.items():
        s=segments[i]
        if 'source_events' in s or fixed or 'when_beats' in s:
            continue
        line=lines[idx]
        cut=s['start_seconds']
        bar=240/s['bpm']
        sec=sections[line.section]
        if cut<sec['start']-.08 or cut+bar>sec['end']+.08:
            continue
        cur=_signature(audio,music.timeline.onsets,music.timeline.rate,cut,cut+bar)
        if cur is None:
            continue
        options=[]
        if i-1 in parts and lines[parts[i-1]].section==line.section and cut-bar>=sec['start']-.08:
            last=_signature(audio,music.timeline.onsets,music.timeline.rate,cut-bar,cut)
            score=_affinity(last,cur)
            if score>=.66:
                options.append((score+.045,i-1,True,score))
        for j,past in openings.items():
            other=lines[parts[j]]
            if (other.section!=line.section and other.label!=line.label) or abs(
                    segments[j]['bpm']/s['bpm']-1)>.08:
                continue
            score=_affinity(past,cur)
            if score>=.67:
                credit=.07 if line.reference==parts[j] else 0.
                options.append((score+credit,j,False,score))
        if options:
            # The audio cannot know which references share a playable
            # rhythm. Preserve a second option until the prefix is known.
            ranked=[dict(reference=j,seam=seam,similarity=round(score,5))
                    for _,j,seam,score in sorted(options,reverse=True)[:2]]
            answers[i]=dict(ranked[0],alternatives=ranked[1:])
        openings[i]=cur
    return SectionPlan(sections,lines,targets,parts,answers)
