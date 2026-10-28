"""Compare actual time-domain strain to matching official donor phrases."""
from fractions import Fraction
import numpy as np


def strain(events, bpm, mapped_beats=None):
    beats=[float(Fraction(e['beat'])) for e in events] if mapped_beats is None else list(mapped_beats)
    if len(beats)!=len(events):raise ValueError('采音数与配置不一致')
    if bpm<=0 or any(b<a for a,b in zip(beats,beats[1:])):raise ValueError('时间轴无效')
    times=np.asarray(beats)*60/bpm
    counts=[len(e['objects']) for e in events]
    peak=0;left=0;total=0
    for right,time in enumerate(times):
        total+=counts[right]
        while left<right and time-times[left]>=1.:
            total-=counts[left];left+=1
        peak=max(peak,total)
    # Same-hand assignment is left to MaiMuriDX. This is an additional
    # difficulty measure for successive single outer attacks, not a checker.
    motion=0.
    for i in range(1,len(events)):
        a,b=events[i-1]['objects'],events[i]['objects']
        if len(a)==len(b)==1 and a[0][0] in '12345678' and b[0][0] in '12345678':
            d=abs(int(a[0][0])-int(b[0][0]));d=min(d,8-d)
            motion=max(motion,d/max(float(times[i]-times[i-1]),.001))
    return np.asarray([peak,motion],dtype=float)


def envelope(rows):
    values=np.stack([strain(r['events'],r['bpm']) for r in rows])
    # No relaxed multiplier that lets fast donors become harder at new BPM.
    return np.quantile(values,.95,axis=0)


def within(row,bpm,limits,mapped_beats=None):
    return bool(np.all(strain(row['events'],bpm,mapped_beats)<=limits+1e-6))
