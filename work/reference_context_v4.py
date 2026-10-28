"""Shared training/inference retrieval with explicit weak-label provenance."""
import hashlib
import math
from chart_schema_v3 import ALPHABET

LEGACY_POLICY = 'verified-only-v1'
REFERENCE_POLICY = 'community-context-tempo-v2'
TOUCH_IDS = frozenset(ALPHABET.index(c) + 3 for c in 'ABCDE')


def compatible(candidate, target):
    label = candidate['catalog']
    if label.get('status') not in ('verified', 'weak'):
        return False
    if label.get('quality_weight',1)<=0:return False
    if candidate.get('split', 'train') != 'train':
        return False
    if candidate['difficulty'] != target['difficulty']:
        return False
    if abs(float(candidate['level']) - float(target['level'])) > .400001:
        return False
    if target.get('audio_sha256') and candidate.get('audio_sha256') == target['audio_sha256']:
        return False
    wanted, actual = target['chart_type'], candidate['chart_type']
    if wanted != 'unknown' and actual not in (wanted, 'unknown'):
        return False
    # Unknown does not become a verified SD/DX label. A Standard reference must
    # nevertheless be touch-free; DX supports the non-touch geometry too.
    if wanted == 'standard' and candidate.get('has_touch', bool(TOUCH_IDS.intersection(candidate['tokens']))):
        return False
    return True


def choose_reference(candidates, target):
    ranked = []
    bpm = float(target.get('bpm') or 0)
    for candidate in candidates:
        if not compatible(candidate, target):
            continue
        other = float(candidate.get('bpm') or 0)
        distance = abs(math.log2(other / bpm)) if bpm > 0 and other > 0 else 0.
        if distance > math.log2(1.5):
            continue
        ranked.append((distance, candidate))
    if not ranked:
        return None
    # Prefer nearby tempos, retain alternatives instead of always selecting
    # the same nearest phrase. Stable ties make fixed-song A/B reproducible.
    closest = min(value[0] for value in ranked)
    salt = str(target.get('audio_sha256', '')) + ':' + str(target.get('start', '0'))
    nearby = [row for distance, row in ranked if distance <= closest + .08]
    return min(nearby, key=lambda row: hashlib.sha256(
        (salt + ':' + str(row.get('audio_sha256', row.get('chart', ''))) + ':' +
         str(row.get('start', ''))).encode('utf-8')).digest())
