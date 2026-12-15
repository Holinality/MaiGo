"""Softly guide token sampling with the trained whole-chart plan head."""
from collections import Counter,defaultdict
from math import expm1,sqrt
from fractions import Fraction
import re
import numpy as np
from chart_schema_v3 import ALPHABET, TOKEN_BY_CHAR, parse_chart, parse_object

def token(char):return TOKEN_BY_CHAR[char]

class PlanGuidance:
    def __init__(self,predicted,cells,chart_type):
        self.predicted=np.asarray(predicted,dtype=np.float32);self.chart_type=chart_type
        self.counts=defaultdict(Counter);self.events=Counter(int(Fraction(c['beat'])//4) for c in cells if c['objects'])
        self.positions=Counter();self.targets={}
        for bar,event_count in self.events.items():
            p=self.predicted[min(bar,len(self.predicted)-1)]
            objects=max(event_count,round(max(0.,expm1(float(p[1])))*4))
            self.targets[bar]=dict(objects=objects,slide=round(objects*np.clip(p[2],0,1)),
                hold=round(objects*np.clip(p[3],0,1)),touch=round(objects*np.clip(p[4],0,1)) if chart_type=='dx' else 0,
                break_note=round(objects*np.clip(p[9],0,1)),same=max(0,objects-event_count))
    def _bar(self,cell):return int(Fraction(cell['beat'])//4)
    def adjust(self,logits,text,cell,bpm):
        bar=self._bar(cell);target=self.targets.get(bar,{});have=self.counts[bar]
        if not target:return
        current=text.rsplit('/',1)[-1];remaining=max(1,self.events[bar]-self.positions[bar])
        def bias(chars,name,positive=3.,negative=-4.):
            deficit=target[name]-have[name]
            amount=(positive+2. if deficit>0 and remaining<=deficit+1 else positive*.62) if deficit>0 else negative
            for char in chars:logits[token(char)]+=amount
        if current=='':
            if self.chart_type=='dx':bias('ABCDE','touch',2.6,-5.)
            else:
                for char in 'ABCDE':logits[token(char)]=-float('inf')
        if re.fullmatch(r'[1-8][bx]*',current):
            slide_need=(target['slide']-have['slide'])/max(1,target['slide'])
            hold_need=(target['hold']-have['hold'])/max(1,target['hold'])
            if slide_need>=hold_need:
                bias('<>-pqvVwsz','slide',5.2,-4.);bias('h','hold',2.0,-4.)
            else:
                bias('<>-pqvVwsz','slide',2.0,-4.);bias('h','hold',5.0,-4.)
        elif re.fullmatch(r'(?:[ABDE][1-8]|C)[bxf]*',current):
            bias('h','hold',4.2,-4.)
        if 'b' in current or have['break_note']>=target['break_note']:logits[token('b')]-=6.
        elif have['break_note']<target['break_note'] and remaining<=target['break_note']-have['break_note']+1:logits[token('b')]+=1.8
        try:objects=[parse_object(part,bpm) for part in text.split('/')] if text else []
        except (ValueError,ZeroDivisionError):objects=[]
        if objects:
            projected=have['objects']+len(objects)
            if projected<target['objects'] and target['objects']-projected>=remaining:logits[token('/')]+=2.4
            elif projected>=target['objects']:logits[token('/')]-=4.
    def commit(self,cell,objects):
        bar=self._bar(cell);have=self.counts[bar];self.positions[bar]+=1;have['objects']+=len(objects)
        for obj in objects:
            have['slide']+=obj['kind']=='slide';have['hold']+=obj['kind'] in ('hold','touch_hold')
            have['touch']+=obj['kind'] in ('touch','touch_hold');have['break_note']+='b' in obj['text']
    def expected(self):
        totals=Counter()
        for target in self.targets.values():totals.update(target)
        n=max(1,totals['objects'])
        return dict(objects=totals['objects'],events=sum(self.events.values()),slide_share=totals['slide']/n,
                    hold_share=totals['hold']/n,touch_share=totals['touch']/n,break_share=totals['break_note']/n)

def chart_metrics(text,difficulty):
    cells=parse_chart(text,difficulty);objects=[o for c in cells for o in c['objects']];n=max(1,len(objects))
    patterns=Counter('/'.join(o['text'] for o in c['objects']) for c in cells if c['objects'])
    return dict(objects=len(objects),events=sum(bool(c['objects']) for c in cells),slides=sum(o['kind']=='slide' for o in objects),
        slide_share=sum(o['kind']=='slide' for o in objects)/n,hold_share=sum(o['kind'] in ('hold','touch_hold') for o in objects)/n,
        touch_share=sum(o['kind'] in ('touch','touch_hold') for o in objects)/n,break_share=sum('b' in o['text'] for o in objects)/n,
        most_repeated=patterns.most_common(1)[0] if patterns else ('',0))

def compare_to_plan(text,difficulty,expected):
    actual=chart_metrics(text,difficulty);n=max(1,actual['objects']);findings=[]
    for name in ('slide_share','hold_share','touch_share','break_share'):
        target=float(expected[name]);value=float(actual[name]);tolerance=3*sqrt(max(target*(1-target),.01)/n)+.02
        if abs(value-target)>tolerance:
            findings.append(dict(type='PlanMismatch',field=name,expected=target,actual=value,tolerance=tolerance,
                                 detail=f'{name}: generated {value:.1%}, model planned {target:.1%}'))
    return findings,actual
