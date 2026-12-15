"""Align local music guidance with the two trained Transformer heads.

Bar predictions are not source-chart labels. The only Fit information used
here is the exact tempo map. The input audio and MERT caches stay immutable.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction

import numpy as np

from musical_structure import PLAN_FIELDS

POLICY = 'dual-plan-rhythm-guidance-v1'

def peak_time(t,end):
    """Only measured peaks get 18ms jitter tolerance. Never enter padding."""
    return min(t+.018,end-1.e-9) if t<end else t




def sixteenth_clock(intervals,cells=None):
    """The training target bins floor(beat*4). Retain in-bar tempo changes."""
    if cells is None:
        return np.array([np.linspace(a,b,17) for a,b in intervals],np.float64)
    starts = [Fraction(c['beat']) for c in cells]
    last = Fraction(cells[-1]['end_beat'])
    def seconds(tick):
        beat = Fraction(tick,4)
        if beat>=last:
            return float(Fraction(cells[-1]['end']))
        i = max(0,bisect_right(starts,beat)-1)
        c = cells[i]
        return float(Fraction(c['start']) + (beat-starts[i])*60/Fraction(str(c['bpm'])))
    clock = np.array([[seconds(i*16+j) for j in range(17)] for i in range(len(intervals))])
    if not np.allclose(clock[:,[0,16]],intervals,rtol=0.,atol=1e-6):
        raise ValueError('听谱助手的小节时钟与 Transformer 输入未对齐')
    return clock


class DualMusic:
    """Bounded inference priors over named output dimensions. No new weights."""
    def __init__(self,music,intervals,cells=None):
        self.meter = sixteenth_clock(intervals,cells)
        self.starts = self.meter[:,0].tolist()
        self.edges = [m.tolist() for m in self.meter]
        self.plan_bias = np.zeros((1,len(intervals),len(PLAN_FIELDS)),np.float32)
        self.rhythm_bias = np.zeros((1,len(intervals),16),np.float32)
        self.rhythm = None
        self.learned = None
        peaks = music.timeline.landmarks
        times = [peak_time(p.seconds,self.edges[-1][-1]) for p in peaks]
        for i,(a,b) in enumerate(intervals):
            # Pulse detection is offset from the heard attack by a few ms.
            # A near-boundary transient belongs to only one training cell.
            begin = bisect_left(times,a)
            end = bisect_left(times,b)
            bar = peaks[begin:end]
            if not bar:
                continue
            pressure = light = sustain = avoid_touch = strength = 0.
            for p in bar:
                if 'quiet' in p.tags:
                    continue
                actions = music._intents(p.seconds)
                group = p.seconds in music.group_by_time
                joined = 'ensemble_hit' in p.tags
                confirmed = p.strength>=.45
                accent = 'accent' in actions and confirmed
                soft = 'soften' in actions
                pressure += int((group or joined) and not soft)
                light += int(soft)
                sustain += int('sustain' in actions and p.sustain>=.45)
                avoid_touch += int('no_touch' in actions)
                strength += int(accent)
                # A rhythmic prior is a small log-odds shift, not a forced
                # onset. Quiet bins never receive a beat from model bias.
                slot = bisect_right(self.edges[i],peak_time(p.seconds,self.edges[-1][-1]))-1
                amount = (.16*max(0.,p.strength-.45) + .13*group + .08*joined
                          + .04*('timbre_change' in p.tags and confirmed) + .30*accent)
                if soft:
                    amount = -.25
                old = self.rhythm_bias[0,i,slot]
                if abs(amount)>abs(old):
                    self.rhythm_bias[0,i,slot] = amount
            percussive = min(1.,pressure/3.)
            # Never bias attack/object density or the simultaneous-attack
            # share. Fast-note, contact and publication rules remain separate.
            delta = self.plan_bias[0,i]
            delta[PLAN_FIELDS.index('break_share')] = np.clip(
                .018*percussive + .015*strength - .018*light,-.05,.055)
            delta[PLAN_FIELDS.index('touch_share')] = -min(.060,.009*percussive+.018*avoid_touch)
            delta[PLAN_FIELDS.index('hold_share')] = min(.052,.016*sustain)

    def finish(self,plan,logits):
        if (plan.shape!=self.plan_bias.shape[1:] or logits.shape!=self.rhythm_bias.shape[1:]
                or not np.isfinite(plan).all() or not np.isfinite(logits).all()):
            raise ValueError('双流小节规划或节奏输出无效')
        self.learned = plan.copy()
        # Padded subdivisions of an incomplete last bar have no time span.
        valid = np.diff(self.meter,axis=1)>1e-9
        logits = np.where(valid,logits,-np.inf)
        counts = valid.sum(axis=1)
        if np.any(counts==0):
            raise ValueError('双流节奏头收到了空小节')
        weight = np.exp(logits-logits.max(axis=1,keepdims=True))
        self.rhythm = weight/weight.sum(axis=1,keepdims=True)
        # Deviations from the uniform baseline, bounded even for a very
        # confident head. Never treat a distribution as a note count.
        self.support = np.clip(self.rhythm*counts[:,None]-1.,-1.,1.)

    def at(self,t,*,acoustic=False):
        if acoustic:
            t = peak_time(t,self.edges[-1][-1])
        elif t<self.edges[-1][-1]:
            t = min(t+1.e-9,self.edges[-1][-1]-1.e-9)
        i = bisect_right(self.starts,t)-1
        if i<0 or t>=self.edges[i][-1]:
            return 0.
        return float(self.support[i,bisect_right(self.edges[i],t)-1])

    def report(self,updates):
        return dict(policy=POLICY,updates=int(updates),bars=[
            dict(start=edges[0],end=edges[-1],meter=edges,
                 plan=self.learned[i].tolist(),rhythm=self.rhythm[i].tolist(),
                 plan_prior=self.plan_bias[0,i].tolist(),rhythm_prior=self.rhythm_bias[0,i].tolist())
            for i,edges in enumerate(self.edges)])
