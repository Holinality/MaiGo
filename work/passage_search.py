"""Look ahead over complete musical passages, leaving physical checks to the beam."""
from functools import lru_cache
from math import log1p

import numpy as np

from gesture_texture import gesture_power
from phrase_dialogue import is_fallback_mirror


@lru_cache(maxsize=16384)
def _voice(tokens):
    pads = [int(t[0]) for t in tokens if t[0].isdigit()]
    right = sum(n<=4 for n in pads)
    if len(pads)!=len(tokens):
        family = 3
    elif any('h' in t for t in tokens):
        family = 2
    elif any('[' in t for t in tokens):
        family = 1
    else:
        family = 0
    return family, (2*right-len(pads))/len(tokens)


def _bar(events):
    # Keep the prevailing pulse separate from isolated subdivisions.
    # Geometry stays in hand_flow. Here the left/right balance can change
    # gracefully during a rising or falling response.
    families=[0.]*4
    pulse=[0.]*4
    count=bias=chords=0.
    prev=None
    for t,tokens in events:
        family,side=_voice(tokens)
        families[family]+=1.
        count+=len(tokens)
        chords+=len(tokens)>1
        bias+=side
        if prev is not None:
            gap=t-prev
            pulse[0 if gap<.38 else 1 if gap<.70 else 2 if gap<1.3 else 3]+=1
        prev=t
    n=len(events)
    return [log1p(n),log1p(count),*[x/max(n,1) for x in families],
            *[x/max(n-1,1) for x in pulse],chords/max(n,1),bias/max(n,1)]


def _distance(left,right):
    # Cross a technical cut without resetting the player's pulse. Sharp
    # changes are inexpensive at a musical break (see plan.transition).
    d=np.abs(left[:,None,:]-right[None,:,:])
    speed=.5*(d[:,:,0]+d[:,:,1])
    voice=.5*d[:,:,2:6].sum(axis=-1)
    rhythm=.5*d[:,:,6:10].sum(axis=-1)
    return (2.35*np.maximum(0.,speed-.10)+1.55*voice+1.85*rhythm+
            .65*d[:,:,10]+.22*np.maximum(0.,d[:,:,11]-.8))


def _accent(goals,events,focus):
    if not focus:
        return 0.
    # Each musical line gets one crest, which can be at any beat in the
    # block. No additional notes and no extra credit for stacking BREAKs.
    cost=0.
    for t in focus:
        hit=max((gesture_power(e['objects']) if not g.rapid else .55
                 for g,e in zip(goals,events) if abs(g.cue.seconds-t)<=.044),default=0.)
        cost+=min(1.35,1.7*max(0.,.80-hit))
    return cost


def _measure(index,segment,rows,music,plan):
    start,end=segment['start_seconds'],segment['end_seconds']
    focus=tuple(line.focus for line in plan.lines if line.focus is not None and start<=line.focus<end)
    turns=tuple(x.start for x in plan.lines if start<=x.start<end)
    parts=[line for line in plan.lines if line.start<end and line.end>start]
    beat=60./segment['bpm']
    centre=start+beat*4
    interior=not any(abs(t-centre)<beat for t in turns)
    heads,tails,base=[],[],[]
    for row in rows:
        events=row['events']
        goals=music.goals(index,events)
        played=[((g.cue.seconds-start)/beat,tuple(e['objects'])) for g,e in zip(goals,events)]
        first=_bar([i for i in played if i[0]<4-1.e-6])
        last=_bar([i for i in played if i[0]>=4-1.e-6])
        heads.append(first)
        tails.append(last)
        shape=_accent(goals,events,focus)
        # Apply each decision at its own audible time, not at the block's
        # midpoint. A pickup and the end of the previous phrase may coexist.
        for line in parts:
            group=[tokens for g,(_,tokens) in zip(goals,played)
                   if line.start<=g.cue.seconds<line.end and not g.rapid]
            if len(group)<3:
                continue
            if line.gesture in ('trace','anchor'):
                kind=1 if line.gesture=='trace' else 2
                if not any(_voice(t)[0]==kind for t in group):
                    shape+=.56
            elif line.gesture=='pulse' and not any(_voice(t)[0]==0 for t in group):
                shape+=.38
            elif line.gesture=='paired' and line.focus is not None and start<=line.focus<end:
                if not any(len(t)>1 for t in group):
                    shape+=.36
        base.append(shape)
    head,tail=np.asarray(heads),np.asarray(tails)
    score=np.asarray(base)
    if interior:
        # Avoid a jolt halfway through a line, but leave room for a fill.
        score+=.65*np.maximum(0.,np.abs(head[:,0]-tail[:,0])-.28)
    return head,tail,score



def held_context(segments,path,index,flow,carried):
    """When an old Hold survives a cut, retain the approach to its onset.

    Keeping only the Hold itself loses the other hand and can make an
    inverted grip appear free when the next attack arrives.
    """
    if not carried or not getattr(flow,'performance',False):
        return ()
    cut=segments[index]['start_seconds']
    ongoing=[c for c in carried if c.attack and c.begin<cut-.65 and c.release>cut+1.e-6]
    if not ongoing:
        return ()
    lower=min(c.begin for c in ongoing)-1.4
    contacts=list(carried)
    known=set(carried)
    for j in range(index-1,-1,-1):
        if path[j]:
            for c in flow.phrase(j,segments[j],path[j])[0]:
                if c.release>=lower and c not in known:
                    contacts.append(c)
        if segments[j]['start_seconds']<=lower:
            break
    return tuple(sorted(contacts,key=lambda c:c.begin))


@lru_cache(maxsize=4096)
def _crossed(timeline):
    from hand_flow import _performance_report
    return _performance_report(timeline,limit=0)['by_reason']['cross_hold']


def handoff_cost(context,timeline,cut):
    if not context or not timeline:
        return 0.
    release=max((c.release for c in context if c.attack and c.begin<cut),default=cut)
    if release<=cut or timeline[0].begin>=release:
        return 0.
    opening=tuple(c for c in timeline if c.begin<=release+.65)
    joined=tuple(sorted(context+opening,key=lambda c:c.begin))
    # The row and the prefix already paid for risks on their own.
    return min(9.,4.*max(0,_crossed(joined)-_crossed(context)-_crossed(opening)))



def _recall(plan,segments,candidates,music):
    """Which real candidates can state a phrase's theme at least once?"""
    from collections import defaultdict
    blocks=defaultdict(list)
    for j,line in enumerate(plan.lines):
        if line.reference is None or line.gesture not in ('trace','anchor'):
            continue
        previous=[]
        for i in sorted(candidates):
            s=segments[i]
            if i not in plan.parts or s['start_seconds']>=line.end or s['end_seconds']<=line.start:
                continue
            matches=set()
            for _,r in candidates[i][0]:
                events=r['events']
                for goal,event in zip(music.goals(i,events),events):
                    if goal.rapid or not line.start<=goal.cue.seconds<line.end:
                        continue
                    tokens=event['objects']
                    if any(t[0].isdigit() and '[' in t and
                           ('h' in t)==(line.gesture=='anchor') for t in tokens):
                        matches.add(r['id'])
                        break
            if matches:
                blocks[i].append((tuple(previous),matches))
                previous.append((i,matches))
    return blocks


def _origin(row):
    return row.get('section_parent',row['id'])


def _recall_credit(opportunities,path,row):
    # Once per response. No advantage in filling every block with slides.
    return sum(4.5 for prior,allowed in opportunities if _origin(row) in allowed
               and not any(path[k] and _origin(path[k]) in seen for k,seen in prior))


class PassageSearch:
    """Backward costs over all available gestures in each passage.

    The potential at the beginning of a phrase is returned at the next
    step. This telescoping difference influences beam pruning without
    charging any part of the future twice. It never certifies feasibility.
    """
    def __init__(self,plan,segments,candidates,composer):
        self.scores={}
        self.position={}
        self.edges={}
        self.echo_edges={}
        self.potential={}
        heads={}
        tails={}
        price={}
        for i in sorted(candidates):
            choices,_=candidates[i]
            if not choices or i not in plan.parts:
                continue
            rows=[row for _,row in choices]
            self.position[i]={r['id']:j for j,r in enumerate(rows)}
            seg=segments[i]
            left,right,local=_measure(i,seg,rows,composer.music_plan,plan)
            heads[i]=left
            tails[i]=right
            self.scores[i]=local
            costs=[float(c)+composer.hand_flow.selection_cost(i,seg,r)+
                   (6. if is_fallback_mirror(r) else 0.) for c,r in choices]
            price[i]=np.asarray(costs)+local
        self.plan=plan
        self.tails=tails
        self.responses=_recall(plan,segments,candidates,composer.music_plan)
        for i in sorted(price,reverse=True):
            future=np.zeros(len(price[i]))
            if i+1 in price:
                next_seg=segments[i+1]
                strength=plan.transition(i+1,next_seg['start_seconds'],60./next_seg['bpm'])
                if strength:
                    edge=strength*_distance(tails[i],heads[i+1])
                    self.edges[i+1]=edge
                    future=(edge+price[i+1]+self.potential[i+1]).min(axis=1)
                    future-=future.min()
            self.potential[i]=future

    def prefix_cost(self,index,path,row,context,flow,segment):
        paid=_recall_credit(self.responses.get(index,()),path,row)
        if context:
            opening=flow.phrase(index,segment,row)[0]
            return handoff_cost(context,opening,segment['start_seconds'])-paid
        return -paid

    def register_echoes(self,index,segment,echoes,music):
        # Echoes change only the receiving bar's geometry. Re-evaluate
        # that edge on its own clock. The tail and backward price survive.
        if echoes and index in self.edges:
            rows=[r for _,r in echoes]
            heads,_,_=_measure(index,segment,rows,music,self.plan)
            strength=self.plan.transition(index,segment['start_seconds'],60./segment['bpm'])
            current=strength*_distance(self.tails[index-1],heads)
            for j,row in enumerate(rows):
                self.echo_edges[index,row['id']]=current[:,j]

    def cost(self,index,previous,row):
        if index not in self.position:
            return 0.
        j=self.position[index][row.get('section_parent',row['id'])]
        value=self.scores[index][j]+self.potential[index][j]
        if previous and index in self.edges:
            k=self.position[index-1][previous.get('section_parent',previous['id'])]
            echo=self.echo_edges.get((index,row['id']))
            incoming=echo[k] if echo is not None else self.edges[index][k,j]
            value+=incoming-self.potential[index-1][k]
        return float(value)
