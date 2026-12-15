"""Allocate a calibrated whole-song budget before phrase selection (Audio)."""
import json
import math
import sqlite3

import numpy as np

from difficulty_v041 import strain
from mct_v4_core import HOP, SR


def pulse_slots(audio,start,bpm,width,gate,*,evidence=None):
    """Strong consecutive half-beat attacks, documented in phrase coordinates."""
    if width<7.999:return ()
    step=30/bpm
    track=np.asarray(evidence) if evidence is not None and len(evidence)==len(audio) else audio[:,76]
    values=[]
    for i in range(16):
        t=start+i*step
        lo=max(0,round((t-.22*step)*SR/HOP))
        hi=min(len(track),round((t+.28*step)*SR/HOP))
        values.append(float(np.max(track[lo:hi])) if hi>lo else 0.)
    return tuple(i/2 for i,x in enumerate(values) if x>=gate)


def coverage_mask(positions, minimum):
    """Four two-beat cells. Only fresh attack positions set bits."""
    counts=[0,0,0,0]
    for position in positions:
        if 0<=position<8:
            counts[int(position//2)]+=1
    return sum(1<<index for index,count in enumerate(counts) if count>=minimum)


def allocate(profile, total):
    """Largest remainder, preserving the rounded total and zero-weight silence."""
    weights = np.asarray(profile, dtype=float)
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Invalid phrase allocation weights')
    if weights.sum() == 0:
        return np.zeros(len(weights), dtype=int)
    expected = weights * round(total) / weights.sum()
    result = np.floor(expected).astype(int)
    order = np.argsort(-(expected - result), kind='stable')
    result[order[:round(total) - result.sum()]] += 1
    return result


def ranks(values, active):
    ref = np.sort(values[active])
    return (np.searchsorted(ref, values, 'left') + np.searchsorted(ref, values, 'right')) / (2 * len(ref))


def allocate_extras(attacks, raw, pool, total):
    """Allocate same-time extras using a separate, difficulty-calibrated shape."""
    attacks = np.asarray(attacks)
    rates = np.expm1(raw[:, :2])
    extra_rate = np.divide(np.maximum(rates[:, 1] - rates[:, 0], 0),
                           np.maximum(rates[:, 0], .125))
    pool_rates = np.expm1(np.asarray(pool)[:, :2])
    pool_extra = np.maximum(pool_rates[:, 1] - pool_rates[:, 0], 0) / np.maximum(pool_rates[:, 0], .125)
    center, high = np.quantile(pool_extra, [.5, .95])
    if not high:
        # Largest-remainder budget can still contain extras if the chart-level
        # reference includes a few rare multi-presses outside this phrase pool.
        return allocate(attacks, total)
    # Preserve room for single-note rhythm even when the onset track is busy.
    # The floor is a prior from same-level phrases, so a slightly underconfident
    # model does not put all extras into the few windows it thinks are chords.
    floor = max(.06, .45 * center)
    per_attack = np.clip(.7 * extra_rate + .3 * center, floor, max(high, floor))
    return allocate(attacks * per_attack, total)


def density_budget(predicted, field, band, beats):
    """Stay inside the exportable count range before freezing the beat grid."""
    if not band:
        return round(predicted)
    # The renderer closes the last cell with a whole-beat gap. Depending on
    # its phase that can add less than one beat to the full song, including
    # rests. Never compress this denominator to just the audible sections.
    low=math.expm1(band['q05'][field])
    high=math.expm1(band['q95'][field])
    upper=math.floor(high*beats+1e-9)
    lower=math.ceil(low*(beats+1)-1e-9)
    if lower>upper:
        lower=math.ceil(low*beats-1e-9)
    if lower>upper:
        return round(predicted)
    return min(upper,max(lower,round(predicted)))


def build(composer, audio, segments, bpm):
    db = sqlite3.connect((composer.bank/'phrases.sqlite').resolve().as_uri()+'?mode=ro', uri=True)
    try:
        docs = db.execute("SELECT metrics FROM charts WHERE split='train' AND chart_type=? AND difficulty=? AND abs(level-?)<0.00001",
                          (composer.chart_type, composer.difficulty, composer.level)).fetchall()
    finally:
        db.close()
    if not docs:
        raise ValueError('全曲负荷模式需要该谱种、难度槽及精确定数的训练谱统计')
    center = np.median([json.loads(d[0])['vector'] for d in docs], axis=0)
    exact = [r for r in composer.rows if abs(r['level']-composer.level)<1e-5]
    near = [r for r in exact if abs(math.log2(r['bpm']/bpm))<=math.log2(1.3)]
    pool = near if len(near)>=16 else exact
    if not pool:
        raise ValueError('找不到该精确定数的八拍配置')
    loads = np.array([strain(r['events'],bpm) for r in pool])
    widths = np.array([0 if s.get('silence') else max(0,
                       min(s['end_seconds'],s.get('note_end_seconds',float('inf'))) -
                       s.get('note_start_seconds',s['start_seconds']))*bpm/60 for s in segments])
    active = widths>0
    if not active.any():raise ValueError('全曲负荷规划没有可用音频段')
    raw = np.array([composer.target(audio,s['start_seconds'],s['end_seconds'],bpm) for s in segments])
    activity = []
    onset_track = getattr(composer, 'onset_evidence', audio[:, 76])
    for seg in segments:
        start = max(0, int(seg.get('note_start_seconds',seg['start_seconds'])*SR/HOP))
        stop = max(start + 1, math.ceil(seg.get('note_end_seconds',seg['end_seconds'])*SR/HOP))
        frames = onset_track[start:stop]
        activity.append(float(np.quantile(frames,.85)) if len(frames) else 0.)
    onset = ranks(np.array(activity),active)
    model = ranks(raw[:,1],active)
    evidence = .55*model + .45*onset
    # Labels bias section-level load; onset transients still differentiate
    # eight-beat phrases within the same chorus. These weights are heuristics.
    bias = {'break':-.20,'intro':-.10,'outro':-.06}
    roles = [s.get('semantic_label') for s in segments]
    evidence += np.array([bias.get(r,0.) for r in roles])
    expression = getattr(composer, 'section_expression', None)
    if expression:
        # composer.target already applied expression.apply(target); add only a
        # gentle section-rank nudge so verse/chorus separation stays calibrated.
        evidence += np.array([.08 * expression.bias_for(s['start_seconds'], s['end_seconds']) for s in segments])
    quantile = ranks(evidence,active)
    full_beats = math.ceil((segments[-1]['end_seconds']-segments[0]['start_seconds'])*bpm/60)
    def budget(field):
        raw_total = np.maximum(0,np.expm1(raw[:,field])) @ widths
        reference = np.expm1(center[field]) * widths.sum()
        predicted = math.sqrt(max(1,raw_total) * max(1,reference))
        return density_budget(predicted,field,getattr(composer,'band',None),full_beats)
    # Map the music's within-song rank onto the exact-level empirical phrase
    # distribution, then normalize so audio contrast cannot inflate the budget.
    shape = np.expm1(np.quantile([r['y'][0] for r in pool],.1+.8*quantile))
    attacks = allocate(widths*shape,budget(0))
    extras = allocate_extras(attacks, raw, [r['y'] for r in pool],
                             max(0,round(budget(1))-int(attacks.sum())))
    objects = attacks+extras
    targets = {}; phrases = []
    onset_gate=max(.06,float(np.quantile(onset_track,.8))) if len(onset_track) else .06
    for i,s in enumerate(segments):
        q=float(quantile[i]);t=raw[i].copy()
        t[:2]=np.log1p([attacks[i]/8,objects[i]/8])
        t[2:9]=.72*t[2:9]+.28*center[2:9]
        # Every simultaneous attack consumes at least one extra object.
        t[5] = min(t[5], extras[i] / max(1, attacks[i]))
        peak,motion=np.quantile(loads,.1+.8*q,axis=0)
        role=('silence' if not active[i] else 'recovery' if q<.2 else
              'late_peak' if q>=.8 and i>=.8*len(segments) else 'peak' if q>=.8 else 'body')
        # A clipped opening still uses the original phrase clock. Avoid
        # requiring pulse coverage in the leading silent grid cells.
        slots=pulse_slots(audio,s['start_seconds'],bpm,widths[i],onset_gate,evidence=onset_track) if (
            attacks[i]>=8 and role!='recovery' and 'note_start_seconds' not in s) else ()
        slots=slots if len(slots)>=14 else ()
        targets[s['start_seconds']]=(t,peak,motion,slots)
        phrases.append(dict(start=s['start_seconds'],end=s['end_seconds'],music_label=roles[i],
                            role=role,attacks=int(attacks[i]),objects=int(objects[i]),
                            peak_1s=float(peak),outer_motion=float(motion),relative_load=q,pulse_slots=slots))
    return targets,dict(schema='mct-song-workload/1',level=composer.level,reference_charts=len(docs),
        reference_phrases=len(pool),tempo_matched=pool is near,bpm=bpm,
        attack_budget=int(attacks.sum()),object_budget=int(objects.sum()),phrases=phrases)
