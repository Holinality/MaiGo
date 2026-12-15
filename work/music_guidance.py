"""Explicit, per-audio chart guidance. Intervals are half-open in audio seconds."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import tempfile


_ROOT = Path(__file__).resolve().parents[1] / 'output-mct-v4' / 'music-guidance'
_OPPOSITE = {'accent': 'soften', 'soften': 'accent'}
_INTENTS = ('accent', 'soften', 'no_touch', 'sustain', 'mirror')


def _path(digest, root):
    if not isinstance(digest, str) or not re.fullmatch('[0-9a-fA-F]{64}', digest):
        raise ValueError('音乐指示需要完整的音频 SHA256 摘要')
    path = (_ROOT if root is None else Path(root)) / (digest.lower() + '.json')
    if path.is_symlink():
        raise ValueError('音乐指示文件不能是符号链接')
    return path


def _interval(start, end):
    if any(type(t) not in (int, float) for t in (start, end)):
        raise ValueError('音乐指示的起止秒数必须为数值')
    try:
        left, right = float(start), float(end)
    except OverflowError as exc:
        raise ValueError('音乐指示的起止秒数超出范围') from exc
    if not 0 <= left < right or not math.isfinite(right):
        raise ValueError('音乐指示需要非负、有限且递增的起止秒数')
    return left, right


def _normalize(items):
    if not isinstance(items, list):
        raise ValueError('音乐指示必须是列表')
    layers = {intent: [] for intent in _INTENTS}
    for item in items:
        if not isinstance(item, dict) or item.keys() != {'start', 'end', 'intent'}:
            raise ValueError('音乐指示只能包含 start、end 和 intent')
        intent = item['intent']
        if not isinstance(intent, str) or intent not in layers:
            raise ValueError('未知的音乐指示')
        layers[intent].append(_interval(item['start'], item['end']))

    # Merge each layer independently, even when another layer interleaves it.
    merged = []
    for intent, intervals in layers.items():
        previous = None
        for start, end in sorted(intervals):
            if previous is not None and start <= previous['end']:
                previous['end'] = max(previous['end'], end)
            else:
                previous = dict(start=start, end=end, intent=intent)
                merged.append(previous)
    merged.sort(key=lambda x: (x['start'], x['end'], x['intent']))
    # An external file with two contradictory strengths has no edit order.
    strength_end = 0.
    for item in merged:
        if item['intent'] in _OPPOSITE:
            if item['start'] < strength_end:
                raise ValueError('同一时间段不能同时加强和减弱')
            strength_end = item['end']
    return merged


def edit_guidance(items, start, end, intent) -> list[dict]:
    """Return an edited copy. Only save_guidance writes to disk."""
    if not isinstance(intent, str) or intent not in (*_INTENTS, 'clear'):
        raise ValueError('未知的音乐指示操作')
    start, end = _interval(start, end)
    result = []
    for item in _normalize(items):
        affected = intent == 'clear' or item['intent'] == _OPPOSITE.get(intent)
        if not affected or item['end'] <= start or item['start'] >= end:
            result.append(item)
            continue
        if item['start'] < start:
            result.append(dict(item, end=start))
        if item['end'] > end:
            result.append(dict(item, start=end))
    if intent != 'clear':
        result.append(dict(start=start, end=end, intent=intent))
    return _normalize(result)


def load_guidance(digest, *, root=None) -> list[dict]:
    """A new track has no instructions. Never replace a malformed file on read."""
    path = _path(digest, root)
    try:
        text = path.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        return []
    return _normalize(json.loads(text))


def save_guidance(digest, items, *, root=None) -> list[dict]:
    """Validate first and atomically replace only the selected audio's file."""
    path = _path(digest, root)
    normalized = _normalize(items)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                       suffix='.tmp', delete=False)
    try:
        with temp:
            json.dump(normalized, temp, indent=2, allow_nan=False)
            temp.write('\n')
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)
    return normalized
