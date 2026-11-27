"""Assemble high-level fixed-clock candidates from short bank configurations."""
from contextlib import closing
from fractions import Fraction as F
from hashlib import sha256
import json
from functools import lru_cache
import re
import numpy as np
import sqlite3

from chart_geometry_v4 import transform_text
from chart_schema_v3 import note_timing
from mct_v4_core import fingerprint, metrics


@lru_cache(maxsize=32768)
def timed_token(token, donor_bpm, target_bpm, rotation):
    """Preserve physical durations when a short configuration changes clock."""
    token=transform_text(token,rotation)
    if '[' not in token or donor_bpm==target_bpm:
        return token
    scale=F(str(target_bpm))/F(str(donor_bpm))
    hold='h' in token.split('[',1)[0]

    def timing(match):
        wait,span=note_timing(match[0],donor_bpm,allow_zero=hold)
        span*=scale
        ratio=f'{4*span.denominator}:{span.numerator}'
        if hold or wait*scale==1:
            return '['+ratio+']'
        return '['+f'{float(wait*60/F(str(donor_bpm))):.12f}##'+ratio+']'

    return re.sub(r'\[[^\]]+\]',timing,token)


@lru_cache(maxsize=32768)
def pressure(token,bpm):
    # Rank rotations around recent contacts. The independent checker remains
    # responsible for exact pads, hand occupancy, slide paths and all verdicts.
    zone=token[0]
    pad=token[:2] if zone in 'ABDE' else zone
    seconds=.067
    if 'h' in token.split('[',1)[0] and '[' in token:
        seconds=max(seconds,float(note_timing(token,bpm,allow_zero=True)[1])*60/bpm)
    return pad,seconds


class HighPhraseBank:
    def __init__(self, composer):
        with closing(sqlite3.connect((composer.bank/'phrases.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as con:
            rows=con.execute("""SELECT song,bpm,events FROM phrases
                WHERE split='train' AND chart_type=? AND beats=8 AND entry_clear=1
                  AND level BETWEEN ? AND ?
                ORDER BY id""",(composer.chart_type,composer.level-.400001,composer.level+.400001)).fetchall()
        self.pools={}
        # Keep deterministic coverage across donors and across attack counts.
        sample=np.linspace(0,len(rows)-1,min(420,len(rows)),dtype=int) if rows else []
        for i in sample:
            song,bpm,encoded=rows[i]
            events=json.loads(encoded)
            times=[float(F(item['beat']))*60/bpm for item in events]
            for size in range(1,7):
                for start in range(0,len(events)-size+1,max(1,size-1)):
                    block=events[start:start+size]
                    delta=tuple(times[i+1]-times[i] for i in range(start,start+size-1))
                    self.pools.setdefault(size,[]).append((delta,song,block))
        self.indices={}
        for size,entries in self.pools.items():
            self.indices[size]=np.array([entry[0] for entry in entries],dtype=np.float32)

    def alternatives(self, composer, target, start, bpm, beats, *, clock=None, tail_limit=None):
        from audio_when import mapped_end
        from when_what_where import geometry_key
        if not beats or not self.pools:
            return []
        beats=tuple(F(b).limit_denominator(200000) if isinstance(b,(float,np.floating)) else F(b) for b in beats)
        times=np.asarray([pair[0] for pair in clock] if clock else [float(b)*60/bpm for b in beats])
        times-=times[0]
        target_bpms=tuple(float(pair[1]) for pair in clock) if clock else (float(bpm),)*len(beats)
        seed=int.from_bytes(sha256(f"{composer.planning_seed}:{start}:high".encode()).digest()[:8],'big')
        rng=np.random.default_rng(seed)
        rankings={}
        def nearest(a,b):
            key=(a,b)
            if key not in rankings:
                size=b-a
                pool=self.pools[size]
                gaps=np.diff(times[a:b])
                distance=np.abs(self.indices[size]-gaps).sum(axis=1)
                nearest=np.argsort(distance,kind='stable')[:min(48,len(pool))]
                rankings[key]=[pool[i] for i in nearest]
            return rankings[key]

        seen=set()
        result=[]
        for i in range(144):
            events=[]
            songs=[]
            begin=0
            contacts={}
            while begin<len(beats):
                size=min(len(beats)-begin, 3+(i+begin)%4)
                pool=nearest(begin,begin+size)
                if not pool:
                    break
                _,song,block=pool[int(rng.integers(len(pool)))]
                rotation=int(rng.integers(8))
                for j,item in enumerate(block,begin):
                    target_bpm=target_bpms[j]
                    instant=times[j]
                    rotations=[(rotation+shift)%8 for shift in (0,2,4,6,1,3,5,7)]
                    best=None
                    for orientation in rotations:
                        objects=[timed_token(token,float(item['bpm']),target_bpm,orientation)
                                 for token in item['objects']]
                        occupancy=[pressure(token,target_bpm) for token in objects]
                        cost=sum(max(0.,contacts.get(pad,-1.)-instant) for pad,_ in occupancy)
                        if best is None or cost<best[0]:
                            best=cost,objects,occupancy
                        if cost==0:
                            break
                    _,objects,occupancy=best
                    for pad,length in occupancy:
                        contacts[pad]=max(contacts.get(pad,instant),instant+length)
                    events.append(dict(beat=str(beats[j]),bpm=target_bpm,objects=objects))
                songs.append(song)
                begin+=size
            if len(events)!=len(beats):
                continue
            signature=fingerprint([(e['beat'],e['objects'],e['bpm']) for e in events])
            if signature in seen:
                continue
            seen.add(signature)
            row=dict(id='high:'+signature,song=songs[0],bpm=bpm,beats=8,motif=signature,
                     events=events,where_geometry=geometry_key(events),geometry=dict(rotation=0,mirror=False),
                     level=composer.level)
            if tail_limit is not None and float(mapped_end(row,beats))>tail_limit+1e-7:
                continue
            row['stats']=metrics(events,8)
            row['y']=np.asarray(row['stats']['vector'],dtype=np.float32)
            loss=float(np.mean(np.square((row['y']-target)/composer.ys)))
            result.append((loss+2.,row))
        return sorted(result,key=lambda candidate:candidate[0])
