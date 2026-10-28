"""Deterministic corruption probes; ONLY the external checker supplies labels."""
from copy import deepcopy
from fractions import Fraction

from strict_policy_v041 import POLICY
KINDS = ('official', 'added_occupation', 'rapid_same_key', 'slide_head_contact',
         'slide_tail_contact', 'multi_touch', 'hold_release_contact',
         'near_tail_300ms', 'near_overlay_50ms')


def validation_gate(evaluation):
    groups=evaluation.get('risk_validation_by_kind',{})
    positives=sum(g['positives'] for g in groups.values())
    total=sum(g['samples'] for g in groups.values())
    negatives=total-positives
    if not positives or not negatives:
        return dict(accepted=False,reason='缺少独立双类别验证',balanced_accuracy=None)
    missed=sum(g['false_negatives'] for g in groups.values())
    false=sum(g['false_positives'] for g in groups.values())
    recall=1-missed/positives; specificity=1-false/negatives
    balanced=(recall+specificity)/2
    return dict(accepted=balanced>=.8 and recall>=.9 and specificity>=.8,
                balanced_accuracy=balanced,recall=recall,specificity=specificity,
                majority_baseline=max(positives,negatives)/total,
                reason='必须同时通过均衡准确率、召回率和特异度门槛；始终保留整谱动态检查')


def variants(events, bpm):
    """Preserve every donor object. Probe timing and occupation, not syntax errors.

    The added geometry is deliberately explicit so all probes are reproducible.
    A corruption is not automatically a negative: checker-clean probes stay clean.
    """
    probes = {
        'official': [],
        'added_occupation': [('0', ['1h[4:8]', '5h[4:8]'])],
        'rapid_same_key': [('0', ['3']), ('1/64', ['3'])],
        'slide_head_contact': [('0', ['1-5[4:1]']), ('1', ['1'])],
        'slide_tail_contact': [('0', ['1-5[4:1]']), ('2', ['5'])],
        # Additional probes cover failure families seen in real composed
        # charts. Labels still come from MaiMuriDX; probe names are not labels.
        'multi_touch': [('0', ['1', '2', '3', '4', '5'])],
        'hold_release_contact': [('0', ['6h[4:2]']), ('2', ['6'])],
        'near_tail_300ms': [('0', ['1-5[4:1]']),
                          (str(Fraction(2)+Fraction(str(bpm))/200), ['5'])],
        'near_overlay_50ms': [('0', ['3']), (str(Fraction(str(bpm))/1200), ['3'])],
    }
    for kind in KINDS:
        merged = {}
        for event in deepcopy(events) + [dict(beat=t, bpm=bpm, objects=objects) for t, objects in probes[kind]]:
            beat = Fraction(event['beat'])
            if beat not in merged:
                merged[beat] = dict(beat=str(beat), bpm=event['bpm'], objects=[])
            merged[beat]['objects'].extend(event['objects'])
        yield kind, [merged[t] for t in sorted(merged)]
