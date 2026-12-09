"""Assemble fixed-clock candidates from verified bank configurations."""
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


def _place_block(block, begin, beats, times, target_bpms, rotation, contacts):
    best=None
    for shift in (0,2,4,6,1,3,5,7):
        orientation=(rotation+shift)%8
        occupied=contacts.copy();events=[];cost=0.
        for j,item in enumerate(block,begin):
            bpm=target_bpms[j];instant=times[j]
            objects=[timed_token(token,float(item['bpm']),bpm,orientation) for token in item['objects']]
            occupancy=[pressure(token,bpm) for token in objects]
            cost+=sum(max(0.,occupied.get(pad,-1.)-instant) for pad,_ in occupancy)
            for pad,length in occupancy:
                occupied[pad]=max(occupied.get(pad,instant),instant+length)
            events.append(dict(beat=str(beats[j]),bpm=bpm,objects=objects))
        if best is None or cost<best[0]:best=cost,events,occupied
        if cost==0:break
    return best[1],best[2]


class HighPhraseBank:
    def __init__(self, composer):
        self.strict=composer.level<14.8
        parameters=(composer.chart_type,composer.level-.400001,composer.level+.400001,
                    not self.strict,composer.difficulty)
        with closing(sqlite3.connect((composer.bank/'phrases.sqlite').resolve().as_uri()+'?mode=ro',uri=True)) as con:
            columns={row[1] for row in con.execute('PRAGMA table_info(phrases)')}
            if 'chart_type' not in columns:
                # Old mixed banks support the existing whole-phrase DX route.
                # Their rows cannot certify cabinet type for block assembly.
                self.pools={}
                return
            chart='source_chart' if 'source_chart' in columns else "''"
            origin='start' if 'start' in columns else 'NULL'
            rows=con.execute(f"""SELECT id,song,bpm,{origin},events,{chart} FROM phrases
                WHERE split='train' AND chart_type=? AND beats=8 AND entry_clear=1
                  AND level BETWEEN ? AND ? AND (? OR difficulty=?) ORDER BY id""",parameters).fetchall()
            if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='offset_phrases'").fetchone():
                rows.extend(con.execute("""SELECT 'offset:'||id,song,bpm,start,events,source_chart FROM offset_phrases
                    WHERE chart_type=? AND level BETWEEN ? AND ? AND (? OR difficulty=?) ORDER BY id""",parameters).fetchall())
        self.pools={}
        sample=np.linspace(0,len(rows)-1,min(420,len(rows)),dtype=int) if rows else []
        for i in sample:
            identifier,song,bpm,source_start,encoded,chart=rows[i]
            events=json.loads(encoded)
            times=[float(F(item['beat']))*60/bpm for item in events]
            for size in range(1,7):
                for start in range(0,len(events)-size+1,max(1,size-1)):
                    block=events[start:start+size]
                    delta=tuple(times[i+1]-times[i] for i in range(start,start+size-1))
                    source=dict(id=identifier,song=song,source_chart=chart,source_start=source_start,
                                first_attack=start,count=size,bpm=bpm)
                    self.pools.setdefault(size,[]).append((delta,block,source))
        self.indices={size:np.asarray([entry[0] for entry in entries],dtype=np.float32)
                      for size,entries in self.pools.items()}
        self.tempos={size:np.asarray([entry[2]['bpm'] for entry in entries]) for size,entries in self.pools.items()}

    def alternatives(self, composer, target, start, bpm, beats, *, clock=None, tail_limit=None):
        from audio_when import mapped_end
        from difficulty_v041 import within
        from when_what_where import geometry_key
        if not beats or not self.pools:
            return []
        beats=tuple(F(b).limit_denominator(200000) if isinstance(b,(float,np.floating)) else F(b) for b in beats)
        times=np.asarray([pair[0] for pair in clock] if clock else [float(b)*60/bpm for b in beats],dtype=float)
        times-=times[0]
        target_bpms=tuple(float(pair[1]) for pair in clock) if clock else (float(bpm),)*len(beats)
        strain_beats=(times*bpm/60).tolist()
        seed=int.from_bytes(sha256(f"{composer.planning_seed}:{start}:high".encode()).digest()[:8],'big')
        rng=np.random.default_rng(seed)
        rankings={}

        def nearest(a,b):
            key=(a,b)
            if key not in rankings:
                size=b-a;pool=self.pools[size];gaps=np.diff(times[a:b])
                eligible=np.arange(len(pool))
                if self.strict:
                    tempos=self.tempos[size];section=target_bpms[a:b]
                    eligible=np.flatnonzero((tempos>=max(section)/1.5)&(tempos<=min(section)*1.5))
                distance=np.abs(self.indices[size][eligible]-gaps).sum(axis=1)
                indices=eligible[np.argsort(distance,kind='stable')[:48]]
                rankings[key]=[pool[i] for i in indices]
            return rankings[key]

        # Find exact block lengths before drawing candidates. For nontrivial
        # ordinary phrases, keep gestures of at least two authored attacks.
        sizes=tuple(sorted(size for size in self.pools if not self.strict or len(beats)==1 or size>=2))
        endings={len(beats):()}
        for begin in range(len(beats)-1,-1,-1):
            options=tuple(size for size in sizes if begin+size in endings and nearest(begin,begin+size))
            if options:endings[begin]=options
        if 0 not in endings:return []

        seen=set();result=[]
        for i in range(96 if self.strict else 144):
            events=[];sources=[];begin=0;contacts={}
            while begin<len(beats):
                requested=min(len(beats)-begin,3+(i+begin)%4)
                size=min(endings[begin],key=lambda option:(abs(option-requested),-option))
                pool=nearest(begin,begin+size)
                _,block,source=pool[int(rng.integers(len(pool)))]
                rotation=int(rng.integers(8))
                if self.strict:
                    placed,contacts=_place_block(block,begin,beats,times,target_bpms,rotation,contacts)
                    events.extend(placed)
                else:
                    for j,item in enumerate(block,begin):
                        placed,contacts=_place_block((item,),j,beats,times,target_bpms,rotation,contacts)
                        events.extend(placed)
                sources.append(source)
                begin+=size

            signature=fingerprint([(e['beat'],e['objects'],e['bpm']) for e in events])
            if signature in seen:continue
            seen.add(signature)
            row=dict(id='high:'+signature,song=sources[0]['song'],bpm=bpm,beats=8,motif=signature,
                     events=events,geometry=dict(rotation=0,mirror=False),level=composer.level,
                     source_chart=sources[0]['source_chart'],donor_blocks=sources)
            if tail_limit is not None and float(mapped_end(row,beats))>tail_limit+1e-7:continue
            if self.strict and not within(row,bpm,composer.strain_limits,strain_beats):continue
            row['stats']=metrics(events,8)
            row['y']=np.asarray(row['stats']['vector'],dtype=np.float32)
            loss=float(np.mean(np.square((row['y']-target)/composer.ys)))
            result.append((loss+2.,row))
        ranked=sorted(result,key=lambda candidate:candidate[0])
        selected=ranked[:48] if self.strict else ranked
        for _,row in selected:row['where_geometry']=geometry_key(row['events'])
        return selected
