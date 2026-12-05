"""Deterministic training schedule and causal-context helpers."""
from __future__ import annotations

import hashlib
import math

from chart_schema_v3 import ALPHABET


LR_WARMUP_FRACTION = .05
LR_MIN_RATIO = .10
EARLY_STOPPING_PATIENCE = 5
CAUSAL_SUFFIX_POLICY = 'causal-suffix-v1'
CAUSAL_SUFFIX_PROBABILITY = .50
CAUSAL_SUFFIX_MIN_FRACTION = .20
CAUSAL_SUFFIX_MAX_FRACTION = .45


def learning_rate_factor(update, total_updates, *, warmup_fraction=LR_WARMUP_FRACTION,
                         min_ratio=LR_MIN_RATIO):
    """Cosine decay with a short linear warmup, indexed by optimizer updates."""
    if not math.isfinite(warmup_fraction) or not 0 <= warmup_fraction < 1:
        raise ValueError('warmup_fraction must be in [0, 1)')
    if not math.isfinite(min_ratio) or not 0 < min_ratio <= 1:
        raise ValueError('min_ratio must be in (0, 1]')
    total = max(1, int(total_updates))
    update = max(0, int(update))
    warmup = math.ceil(total * warmup_fraction)
    if warmup and update < warmup:
        return (update + 1) / warmup
    decay_steps = max(1, total - warmup)
    progress = min(1., max(0., (update - warmup) / decay_steps))
    cosine = .5 * (1. + math.cos(math.pi * progress))
    return min_ratio + (1. - min_ratio) * cosine


def context_input_dropout(identity, epoch):
    """Stable reference/history dropout independent of worker RNG state."""
    digest = hashlib.sha256(f'{identity}:{int(epoch)}:context-dropout'.encode()).digest()
    return digest[0] < 51, digest[1] < 26  # 20% / 10%


def validation_decision(score, best_score, bad_epochs, patience):
    """Return improved, new best, stale count and whether training should stop."""
    if not math.isfinite(score):
        raise ValueError('验证分数非有限，不能标记最佳检查点')
    if best_score is None or score < best_score - max(1e-6, best_score * 1e-4):
        return True, score, 0, False
    stale = int(bad_epochs) + 1
    return False, best_score, stale, stale >= int(patience)


def causal_target_prefix(tokens, *, identity, epoch,
                         probability=CAUSAL_SUFFIX_PROBABILITY):
    """Return a comma-aligned target prefix length for suffix-only supervision."""
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('probability must be in [0, 1]')
    if probability <= 0 or len(tokens) < 64:
        return 0
    digest = hashlib.sha256(f'{identity}:{int(epoch)}:causal-suffix'.encode()).digest()
    if int.from_bytes(digest[:4], 'little') / 2**32 >= probability:
        return 0
    comma = ALPHABET.index(',') + 3
    boundaries = [index for index, token in enumerate(tokens) if token == comma]
    if len(boundaries) < 4:
        return 0
    fraction = CAUSAL_SUFFIX_MIN_FRACTION + (
        CAUSAL_SUFFIX_MAX_FRACTION - CAUSAL_SUFFIX_MIN_FRACTION
    ) * digest[4] / 255
    boundary = max(1, min(len(boundaries) - 2,
                          round((len(boundaries) - 1) * fraction)))
    prefix = boundaries[boundary] + 1
    if prefix < 24 or len(tokens) - prefix < 32:
        return 0
    return prefix
