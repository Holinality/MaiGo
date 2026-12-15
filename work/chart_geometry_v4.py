"""D8 acts on geometry, never on BPM, durations or attack times.

The reflection fixes outer key 1; rotation 7 + reflection is left/right.
A/B are key-centred, D/E are offset half a key (MaiMuriDX core.Pad).
"""
import hashlib
import re
from dataclasses import replace
import numpy as np
from chart_schema_v3 import ALPHABET, TOKEN_BY_CHAR

GEOMETRY_POLICY='d8-physical-arcs-v2'
V1_GEOMETRY='d8-coherent-context-v1'
LEGACY_GEOMETRY='unaugmented-v1'
MIRROR={'<':'>','>':'<','p':'q','q':'p','s':'z','z':'s'}

def map_key(key,rotation=0,mirror=False,zone=''):
    z=int(key)-1
    # D/E angular index is half a sector behind A/B.
    z=(-z+(1 if zone in ('D','E') else 0)) if mirror else z
    return (z+rotation)%8+1

def transform_text(text,rotation=0,mirror=False,*,physical_arcs=True):
    """Length-preserving canonical token transform, including full contexts."""
    chars=list(text);closing=None
    head=current=None
    for i,char in enumerate(text):
        if closing:
            if char==closing:closing=None
            continue
        if char in '([{':
            closing={'(':')','[':']','{':'}'}[char];continue
        if char in ',/\0':
            head=current=None
        elif char=='*':
            current=head
        elif char in '12345678':
            zone=text[i-1] if i and text[i-1] in 'ABDE' else ''
            chars[i]=str(map_key(char,rotation,mirror,zone))
            current=i
            if head is None:head=i
        elif char in '<>' and physical_arcs and current is not None:
            # Simai swaps clockwise aliases on the lower half. Each chain
            # segment starts at the previous endpoint, each branch at the star.
            changed_half=(text[current] in '1278') != (chars[current] in '1278')
            if bool(mirror) != changed_half:
                chars[i]=MIRROR[char]
        elif mirror:chars[i]=MIRROR.get(char,char)
    return ''.join(chars)

def transform_tokens(tokens,rotation=0,mirror=False,*,physical_arcs=True):
    # Special tokens retain their positions. All actual tokens are characters.
    text=''.join(ALPHABET[t-3] if t>=3 else '\0' for t in tokens)
    result=transform_text(text,rotation,mirror,physical_arcs=physical_arcs)
    return [TOKEN_BY_CHAR[c] if t>=3 else t for c,t in zip(result,tokens)]

def augment_item(item,rotation,mirror,*,policy=GEOMETRY_POLICY):
    if policy not in (GEOMETRY_POLICY,V1_GEOMETRY):raise ValueError('Unknown D8 augmentation policy')
    result=dict(item)
    for key in ('tokens','prior_phrase','reference_phrase'):
        result[key]=transform_tokens(item[key],rotation,mirror,physical_arcs=policy==GEOMETRY_POLICY)
    marks=[]
    for pos,token in item['forbidden_tokens']:
        char=ALPHABET[token-3]
        if char not in '12345678':raise ValueError('Unknown constraint geometry')
        mapped=TOKEN_BY_CHAR[str(map_key(char,rotation,mirror))]
        if result['tokens'][pos]==mapped:raise ValueError('D8 constraint contradicts label')
        marks.append([pos,mapped])
    result['forbidden_tokens']=marks
    if 'tempo_examples' in item:
        result['tempo_examples']=[(pos,c if c=='/' else str(map_key(int(c),rotation,mirror)),w,n)
                                  for pos,c,w,n in item['tempo_examples']]
    if 'hand_reach_pairs' in item:
        result['hand_reach_pairs']=[replace(pair,authored=map_key(pair.authored,rotation,mirror),
            alternative=map_key(pair.alternative,rotation,mirror),
            free_keys=tuple(map_key(key,rotation,mirror) for key in pair.free_keys),
            held_key=map_key(pair.held_key,rotation,mirror) if pair.held_key is not None else None)
            for pair in item['hand_reach_pairs']]
    if 'sustain_state' in item:
        source_state=np.asarray(item['sustain_state'])
        state=source_state.copy()
        source_cols=[0]*8
        for key in range(1,9):
            source_cols[map_key(key,rotation,mirror)-1]=key-1
        state[:,3:11]=source_state[:,[3+col for col in source_cols]]
        state[:,11:19]=source_state[:,[11+col for col in source_cols]]
        result['sustain_state']=state
    # plan/rhythm targets, audio, section roles and temporal sustain channels
    # are D8-invariant. They are deliberately not recomputed or perturbed.
    return result

def transform_row(row,rotation,mirror):
    events=[dict(e,objects=[transform_text(t,rotation,mirror) for t in e['objects']]) for e in row['events']]
    return dict(row,id=f"d8:{row['id']}:{rotation}:{int(mirror)}",source_id=row['id'],events=events,
                geometry=dict(rotation=rotation,mirror=mirror,policy=GEOMETRY_POLICY))

def expand_choices(choices,start,banned=()):
    """Keep every identity/family candidate, add bounded coherent variants.

    motif/song identities stay unchanged: rotating the same donor is NOT a new
    learned configuration and must still pay existing repetition penalties.
    """
    out=[]
    for number,(score,row) in enumerate(choices):
        out.append((score,row))
        digest=hashlib.sha256(f"{row['id']}:{start}".encode()).digest()
        variants=[(1+digest[0]%7,False)]
        if number<8:variants.append((7,True))  # Actual left/right mirror.
        for rotation,mirror in variants:
            transformed=transform_row(row,rotation,mirror)
            if transformed['id'] not in banned:out.append((score,transformed))
    return out
