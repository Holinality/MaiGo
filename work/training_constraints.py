"""Counterfactual token constraints from exact full-chart state.

Only proven same-key HOLD/attack conflicts and impossible slide endpoints are
used here. This is NOT a substitute for the independent full-chart simulator.
Ground-truth conflicts are recorded and exempted rather than contradictory CE.
"""
from fractions import Fraction
import re
from chart_schema_v3 import ALPHABET, timing
from chart_schema_v2 import SHAPES
from generation_contracts import slide_routes

POLICY='counterfactual-hold-overlap-and-route-v1'

def build_constraints(cells):
    active=[];result={};exemptions=0
    for cell in cells:
        now=Fraction(cell['start'])
        active=[(key,end) for key,end in active if end>now]
        occupied={key for key,end in active}
        text=cell['text'];offset=0
        while text[offset:offset+1] in ('(', '{'):
            close=')' if text[offset]=='(' else '}'
            offset=text.index(close,offset)+1
        marks=[]
        for obj in cell['objects']:
            raw=obj['text'];kind=obj['kind']
            if kind in ('tap','hold','slide'):
                key=int(raw[0])
                if key in occupied:
                    exemptions+=1
                else:
                    marks.extend((offset,ALPHABET.index(str(k))+3) for k in occupied)
                occupied.add(key)
                if kind=='hold':
                    signature=raw[raw.index('[')+1:raw.index(']')]
                    duration=timing(signature,cell['bpm'],allow_zero=True)[1]*60/Fraction(str(cell['bpm']))
                    active.append((key,now+duration))
                if kind=='slide':
                    head=re.match(r'[1-8][bx]*',raw).end();branch_offset=head
                    for branch in raw[head:].split('*'):
                        start=key
                        for match in re.finditer(r'(pp|qq|V[1-8]|[<>szwvpq-])([1-8])(?:\[[^\]]+\])?b?',branch):
                            shape=match[1];via=int(shape[1]) if shape.startswith('V') else 0
                            shape='V' if via else shape
                            pos=offset+branch_offset+match.start(2)
                            for end in range(1,9):
                                if (start,SHAPES.index(shape),end,via) not in slide_routes():
                                    marks.append((pos,ALPHABET.index(str(end))+3))
                            start=int(match[2])
                        branch_offset+=len(branch)+1
            offset+=len(raw)+1
        result[cell['start']]=marks
    return result,exemptions

def window_constraints(window,cells_by_start,marks):
    cursor=len(cells_by_start[window['start']]['controls']);out=[]
    start,end=Fraction(window['start']),Fraction(window['end'])
    # Caller supplies an ordered dict for a window, keeping build cost linear.
    for key,cell in cells_by_start.items():
        if not start<=Fraction(key)<end:continue
        out.extend([cursor+pos,token] for pos,token in marks[key])
        cursor+=len(cell['text'])
    for pos,token in out:
        if window['tokens'][pos]==token:raise ValueError('Constraint contradicts the positive target')
    return out
