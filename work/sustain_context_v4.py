"""Past-only sustained-note summaries, not a hand-motion simulator."""
from bisect import bisect_left
from fractions import Fraction as F
import math
import numpy as np
from mct_v4_core import object_tail,note_timing

STATE_WIDTH=24
MAX_ACTIONS=32

def build_actions(cells):
    actions=[]
    for cell in cells:
        start=F(cell['start']);bpm=cell['bpm']
        for obj in cell['objects']:
            if obj['kind'] not in ('hold','touch_hold','slide'):continue
            duration=object_tail(obj,bpm)*60/F(str(bpm))
            if duration<=0:continue
            v=np.zeros(STATE_WIDTH,np.float32)
            v[('hold','touch_hold','slide').index(obj['kind'])]=1
            text=obj['text'];head=int(text[0]) if text[0].isdigit() else (int(text[1]) if len(text)>1 and text[1].isdigit() else 0)
            if head:v[3+head-1]=1
            wait=F(0)
            if obj['kind']=='slide':
                for branch in obj['branches']:v[11+branch['segments'][-1]['end']-1]=1
                signature=next(s['timing'] for s in obj['branches'][0]['segments'] if s['timing'])
                wait=note_timing('['+signature+']',bpm)[0]*60/F(str(bpm))
                v[23]=min(1.,math.log1p(len(obj['branches']))/math.log(9))
            elif head:v[11+head-1]=1
            v[22]='b' in text
            actions.append((start,start+duration,start+wait,v))
    return sorted(actions,key=lambda x:x[0])

def state_at(actions,boundary):
    boundary=F(str(boundary))
    # Equality is excluded: notes at the target boundary are future targets.
    cutoff=bisect_left([a[0] for a in actions],boundary)
    active=sorted((a for a in actions[:cutoff] if a[1]>boundary),key=lambda a:a[1])
    selected=active[:MAX_ACTIONS]
    state=np.zeros((max(1,len(selected)),STATE_WIDTH),np.float32)
    for index,(start,end,slide_start,base) in enumerate(selected):
        state[index]=base
        for channel,value in ((19,end-boundary),(20,boundary-start),(21,max(F(0),slide_start-boundary))):
            state[index,channel]=math.log1p(min(60.,max(0.,float(value))))/math.log(61)
    return state,len(selected),max(0,len(active)-MAX_ACTIONS)
