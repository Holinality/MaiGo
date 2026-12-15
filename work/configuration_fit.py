"""Configuration-preserving Fit generation.

The input chart supplies rhythm and note grammar.  The Transformer candidate is
used only to choose a spatial dihedral transform.  Consequently a Fit cannot
collapse an official 100-slide chart into a handful of slides, or invent a
different BREAK/hold/touch distribution.
"""
from collections import Counter
from fractions import Fraction
import re

from chart_schema_v3 import parse_chart


MIRROR_SHAPE = {'<':'>','>':'<','p':'q','q':'p','s':'z','z':'s'}


def map_key(value, rotation=0, mirror=False):
    value = int(value)
    zero = value - 1
    if mirror:
        zero = (-zero) % 8
    return (zero + rotation) % 8 + 1


def transform_object(obj, rotation=0, mirror=False):
    from chart_geometry_v4 import transform_text
    return transform_text(obj['text'],rotation,mirror)


def _prefix(cell):
    raw=cell['text'];prefix=''
    while raw.startswith(('(', '{')):
        close=')' if raw[0]=='(' else '}';end=raw.index(close)+1
        prefix+=raw[:end];raw=raw[end:]
    return prefix


def _keys(cell):
    keys=[]
    for obj in cell['objects']:
        if obj['kind']=='slide':
            keys.append(obj['head'])
            for branch in obj['branches']:
                for segment in branch['segments']:
                    keys.extend(([segment['via']] if segment['via'] else [])+[segment['end']])
        else:
            match=re.match(r'(?:[ABDE])?([1-8])',obj['text'])
            if match:keys.append(int(match.group(1)))
    return Counter(keys)


def _similarity(source_keys,candidate_keys,rotation,mirror):
    score=0
    for left_keys,observed in zip(source_keys,candidate_keys):
        transformed=Counter({map_key(k,rotation,mirror):v for k,v in left_keys.items()})
        score+=sum((transformed & observed).values())
    return score


def configuration_preserving_fit(source_text,candidate_text,difficulty,variant=0):
    """Return a model-oriented Fit while retaining every source configuration."""
    source=parse_chart(source_text,difficulty);candidate=parse_chart(candidate_text,difficulty)
    if not source:
        raise ValueError('Fit 源谱面不能为空')
    # Different subdivisions can place the same attacks at different cell indices.
    attacks=[c for c in source if c['objects']]
    observed=[c for c in candidate if c['objects']]
    if [Fraction(c['start']) for c in attacks] != [Fraction(c['start']) for c in observed]:
        raise ValueError('Fit candidate changed event timing')
    source_keys=[_keys(cell) for cell in attacks]
    candidate_keys=[_keys(cell) for cell in observed]
    ranked=sorted((( _similarity(source_keys,candidate_keys,r,m),r,m)
                   for m in (False,True) for r in range(8)),reverse=True)
    _,rotation,mirror=ranked[variant%len(ranked)]
    rendered=[]
    for cell in source:
        objects='/'.join(transform_object(o,rotation,mirror) for o in cell['objects'])
        rendered.append(_prefix(cell)+objects+',')
    body=source[0]['controls']+''.join(rendered)+'E\n'
    pattern=rf'(?ms)(^&inote_{difficulty}=)([^&]*)(?=^&|\Z)'
    result=re.sub(pattern,lambda match:match[1]+body,source_text,count=1)
    return result,dict(rotation=rotation,mirror=mirror,model_key_match=ranked[variant%len(ranked)][0])
