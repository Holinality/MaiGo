"""Shared training/inference retrieval with explicit weak-label provenance."""
from functools import lru_cache
from pathlib import Path
import hashlib
import math
from chart_schema_v3 import ALPHABET

LEGACY_POLICY = 'verified-only-v1'
TEMPO_POLICY = 'community-context-tempo-v2'
REFERENCE_POLICY = 'community-context-touch-zones-v3'
COMMUNITY_POLICIES = (TEMPO_POLICY, REFERENCE_POLICY)
TOUCH_IDS = frozenset(ALPHABET.index(c) + 3 for c in 'ABCDE')
E_ZONE = ALPHABET.index('E') + 3
FIRST_KEY = ALPHABET.index('1') + 3
LAST_KEY = ALPHABET.index('8') + 3


def chart_key_resolver():
    """Return a bounded canonical-path cache for a single index scan."""
    @lru_cache(maxsize=8192)
    def resolve(name):
        return str(Path(name).resolve()).casefold()
    return resolve


def has_touch_notes(tokens, policy=REFERENCE_POLICY):
    if policy != REFERENCE_POLICY:
        return not TOUCH_IDS.isdisjoint(tokens)
    # Bare E closes every Simai window. Only E followed by a pad is a touch.
    return any(token in TOUCH_IDS and (token != E_ZONE or
               (i + 1 < len(tokens) and FIRST_KEY <= tokens[i + 1] <= LAST_KEY))
               for i, token in enumerate(tokens))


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
    if wanted == 'standard':
        touch = candidate['has_touch'] if 'has_touch' in candidate else has_touch_notes(candidate['tokens'])
        if touch:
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
