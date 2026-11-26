"""Joint whole-chart supervision, distinct from hard playability judgements.

Bars are musical four-beat units, not arbitrary seconds. Eight-bar pooling in
the model is a context scale, not a claim to have detected verse/chorus labels.
"""
from fractions import Fraction
from math import ceil,log1p
import numpy as np
from bisect import bisect_right

PLAN_FIELDS=('event_rate','object_rate','slide_share','hold_share','touch_share',
             'branch_share','chain_complexity','repeat_share','motion','break_share','firework_share','same_time_share')

MULTISCALE_AUDIO_SCHEMA='bar-mean80-quarter8x4-v1'
MULTISCALE_AUDIO_WIDTH=112
_QUARTER_CHANNELS=(0,16,32,48,64,76,77,78)


def pool_bar_audio(audio,left,right,multiscale=False):
    """Pool a bar while retaining quarter-bar onset/timbre ordering in 0.4.3."""
    base=np.zeros(audio.shape[1],np.float32)
    if right>left:base[:]=np.asarray(audio[left:right],np.float32).mean(0)
    if not multiscale:return base
    quarters=np.zeros((4,len(_QUARTER_CHANNELS)),np.float32)
    for quarter in range(4):
        lo=left+round((right-left)*quarter/4)
        hi=left+round((right-left)*(quarter+1)/4)
        if hi>lo:quarters[quarter]=np.asarray(audio[lo:hi,_QUARTER_CHANNELS],np.float32).mean(0)
    return np.concatenate((base,quarters.reshape(-1))).astype(np.float32)

def summarize(cells,audio,sr,hop,sections=None,multiscale=False):
    end_beat=Fraction(cells[-1]['end_beat']);count=max(1,ceil(end_beat/4))
    groups=[[] for _ in range(count)]
    beat_starts=[Fraction(c['beat']) for c in cells]
    for cell in cells:
        groups[min(count-1,int(Fraction(cell['beat'])//4))].append(cell)
    def seconds(beat):
        if beat>=end_beat:return float(Fraction(cells[-1]['end']))
        # Only source timing metadata is used to map music into bar intervals.
        c=cells[max(0,bisect_right(beat_starts,beat)-1)]
        left,right=Fraction(c['beat']),Fraction(c['end_beat'])
        if left<=beat<right:
            return float(Fraction(c['start'])+(beat-left)*60/Fraction(str(c['bpm'])))
        raise ValueError('Missing bar time boundary')
    pooled=np.zeros((count,MULTISCALE_AUDIO_WIDTH if multiscale else 80),np.float32);targets=np.zeros((count,len(PLAN_FIELDS)),np.float32)
    groove=np.zeros((count,16),np.float32);valid=np.zeros(count,np.bool_)
    previous_keys=set()
    bar_times=[]
    for bar,group in enumerate(groups):
        left=max(0,round(seconds(Fraction(bar*4))*sr/hop))
        right=min(len(audio),round(seconds(min(end_beat,Fraction((bar+1)*4)))*sr/hop))
        bar_times.append((seconds(Fraction(bar*4)),seconds(min(end_beat,Fraction((bar+1)*4)))))
        if right>left:
            pooled[bar]=pool_bar_audio(audio,left,right,multiscale);valid[bar]=True
        objects=[];events=branches=segments=repeats=transitions=motion=breaks=0
        for cell in group:
            if not cell['objects']:continue
            events+=1;objects.extend(cell['objects'])
            offset=Fraction(cell['beat'])-bar*4
            groove[bar,min(15,int(offset*4))]+=1
            keys=set()
            for obj in cell['objects']:
                if obj['kind']=='slide':
                    keys.add(obj['head']);branches+=len(obj['branches'])>1
                    segments+=sum(max(0,len(b['segments'])-1) for b in obj['branches'])
                    breaks+=obj['head_break'] or any(b['break_slide'] for b in obj['branches'])
                elif obj['kind'] in ('tap','hold'):
                    keys.add(int(obj['text'][0]));breaks+='b' in obj['text']
            if keys and previous_keys:
                transitions+=1;repeats+=bool(keys&previous_keys)
                motion+=sum(min(min((a-b)%8,(b-a)%8) for b in previous_keys) for a in keys)/len(keys)
            if keys:previous_keys=keys
        n=max(1,len(objects));kinds=[o['kind'] for o in objects]
        beats=float(min(Fraction(4),end_beat-bar*4))
        targets[bar]=[log1p(events/max(beats,.001)),log1p(len(objects)/max(beats,.001)),
            kinds.count('slide')/n,sum(k in ('hold','touch_hold') for k in kinds)/n,
            sum(k in ('touch','touch_hold') for k in kinds)/n,branches/max(1,events),
            log1p(segments/max(1,events)),repeats/max(1,transitions),motion/max(1,transitions)/4,
            breaks/n,sum(o.get('firework',False) for o in objects)/n,
            sum(len(c['objects'])>1 for c in group)/max(1,events)]
        if groove[bar].sum():groove[bar]/=groove[bar].sum()
    if sections is None:
        roles=np.zeros(count,np.int64)
    else:
        from structure_analyzer_v041 import align
        roles=align(sections,bar_times)
    return dict(bar_audio=pooled,plan_target=targets,rhythm_target=groove,
                plan_valid=valid,section_roles=roles,
                bar_times=np.asarray(bar_times,np.float64))
