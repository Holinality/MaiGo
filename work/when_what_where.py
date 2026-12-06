"""Phrase-supported timing, object intent and geometry hypotheses for MCT."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from hashlib import blake2b
import json
import re

import numpy as np
from chart_geometry_v4 import transform_text
from chart_schema_v3 import parse_object
from mct_v4_core import action_kind


def fingerprint(value):
    data = json.dumps(value, separators=(',', ':'), ensure_ascii=True).encode()
    return blake2b(data, digest_size=12).hexdigest()


@lru_cache(maxsize=32768)
def object_intent(text, bpm):
    obj = parse_object(text, bpm)
    if obj['kind'] == 'slide':
        tracks = tuple(sorted((len(branch['segments']),
                               any(s['shape'] == 'w' for s in branch['segments']),
                               bool(branch['break_slide'])) for branch in obj['branches']))
        return ('slide', obj['head_break'], obj['head_ex'], tracks)
    flags = re.sub(r'\[.*?\]|[A-E1-8h]', '', obj['text'])
    return (action_kind(obj, bpm), flags)


def intent_sequence(events):
    return tuple(tuple(sorted(object_intent(t, e['bpm']) for t in e['objects'])) for e in events)


def geometry_key(events):
    # One common rotation/reflection for the whole phrase. Durations,
    # score modifiers and attack spacing are measured outside this key.
    tokens = tuple(tuple(re.sub(r'\[[^\]]*\]|[bxf]', '', t) for t in e['objects']) for e in events)
    return _canonical_geometry(tokens)


@lru_cache(maxsize=8192)
def _canonical_geometry(tokens):
    return fingerprint(min(tuple(tuple(sorted(transform_text(t,r,m) for t in chord))
                                 for chord in tokens) for r in range(8) for m in (False,True)))


def variation(seed, start, stage, key):
    # Stable per hypothesis, independent of ordering, retries or duplicate rows.
    return int(fingerprint([seed, start, stage, key])[:12],16) / 2**48


def staged_choices(ranked, target, scale, rhythm_cost, source_beats, seed, start,
                   limit, required, select_diverse, *, when_accent=None):
    """Budget the shortlist across supported grids, then intents, then donors.

    Fit supplies a single locked WHEN. Audio chooses amongst exact donor grids.
    Only realizations of the same grid and ordered per-event intent compete for
    a WHERE slot. Retain alternate hypotheses for MCT's existing beam and gate.
    """
    grids = defaultdict(lambda: defaultdict(list))
    fit_grid = tuple(map(str, source_beats)) if source_beats is not None else None
    when_costs = {}
    accent_costs = {}
    what_costs = {}
    for original_cost, row in ranked:
        grid = fit_grid or tuple(str(Fraction(e['beat'])) for e in row['events'])
        if grid not in when_costs:
            density_error = (row['y'][0] - target[0]) / scale[0]
            accent_costs[grid] = when_accent(row['events']) if when_accent and fit_grid is None else 0.
            when_costs[grid] = (0. if fit_grid else float(density_error**2) + rhythm_cost(row)
                                + .08 * variation(seed,start,'when',grid))
        intent = intent_sequence(row['events'])
        key = grid,intent
        if key not in what_costs:
            # Existing planner fields 1..8 describe object density, families,
            # simultaneous attacks, branches, chains and BREAK share.
            error = (row['y'][1:9] - target[1:9]) / scale[1:9]
            what_costs[key] = float(np.mean(error**2)) + .12 * variation(seed,start,'what',key)
        geometry_cost = original_cost + .12 * variation(seed,start,'where',row['id'])
        grids[grid][intent].append((geometry_cost,row))

    def interleave(lists):
        # One realization from each hypothesis before reusing its slots.
        for i in range(max((len(items) for items in lists),default=0)):
            for items in lists:
                if i < len(items):
                    yield items[i]

    alternatives = []
    for grid in sorted(grids, key=lambda key: when_costs[key] + accent_costs[key]):
        realizations = []
        for intent in sorted(grids[grid],key=lambda intent:what_costs[grid,intent]):
            cost = when_costs[grid] + what_costs[grid,intent]
            realizations.append([(cost+score,row) for score,row in
                                 sorted(grids[grid][intent],key=lambda item:item[0])])
        alternatives.append(list(interleave(realizations)))
    # Keep the existing reservations for sparse phrases and required families.
    hypotheses = list(interleave(alternatives))
    if fit_grid is None:
        # A strong timing grid also needs alternative articulations. Otherwise
        # an abundance of weak grids can fill the shortlist one candidate each.
        competitive = sorted(hypotheses, key=lambda item: item[0])[:max(1, limit // 3)]
        hypotheses = competitive + hypotheses
    selected = select_diverse(hypotheses,required,limit)
    return [(score, dict(row, where_geometry=geometry_key(row['events']))) for score,row in selected]


def describe(path, segments):
    rows = []
    for row,seg in zip(path,segments):
        if row is None:
            rows.append(None)
            continue
        grid = ([str(Fraction(c['beat'])-seg['begin_beat']) for c in seg['source_events']]
                if 'source_events' in seg else [str(Fraction(e['beat'])) for e in row['events']])
        rows.append(dict(when=grid,what=intent_sequence(row['events']),
                         where_geometry=geometry_key(row['events']),donor=row.get('source_id',row['id'])))
    return rows
