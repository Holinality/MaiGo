"""Discover the newest complete external training checkpoint without copying it."""
from __future__ import annotations

import json
import os
from pathlib import Path
from threading import RLock
import time
import zipfile

from core_version import TRANSFORMER_ENGINE


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
CONFIG = WORK / 'model_import_roots.json'
_CACHE = {}
_LOCK = RLock()


def _configuration():
    roots = []
    latest_only = True
    refresh_seconds = 10.0
    if CONFIG.is_file():
        try:
            value = json.loads(CONFIG.read_text(encoding='utf-8'))
            roots.extend(str(item) for item in value.get('roots', []) if str(item).strip())
            latest_only = bool(value.get('latest_only', True))
            refresh_seconds = max(1.0, min(300.0, float(value.get('refresh_seconds', 10))))
        except (OSError, ValueError, TypeError):
            pass
    if os.environ.get('MCT_MODEL_IMPORT_ROOTS'):
        roots.extend(item for item in os.environ['MCT_MODEL_IMPORT_ROOTS'].split(os.pathsep) if item)
    resolved = []
    seen = set()
    for item in roots:
        try:
            path = Path(item).expanduser().resolve(strict=True)
        except (OSError, ValueError):
            continue
        key = str(path).casefold()
        if not path.is_dir() or path == ROOT or path.is_relative_to(ROOT) or key in seen:
            continue
        seen.add(key)
        resolved.append(path)
    return tuple(resolved), latest_only, refresh_seconds


def _candidate(sidecar, schemas):
    try:
        item = json.loads(sidecar.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if item.get('schema') not in schemas or item.get('complete') is not True:
        return None
    if str(item.get('schema', '')).startswith('mct-context-event-transformer-0.6'):
        from mert_audio import validate_schema as validate_mert_schema
        try:
            validate_mert_schema(item)
        except ValueError:
            return None
    if not all(isinstance(item.get(key), int) for key in ('updates', 'next_epoch', 'next_batch')):
        return None
    path = sidecar.parent / item.get('file', '')
    try:
        if path.parent.resolve() != sidecar.parent.resolve() or not path.is_file():
            return None
        if path.stat().st_size != item.get('size') or not zipfile.is_zipfile(path):
            return None
        saved = float(item.get('saved_at') or max(sidecar.stat().st_mtime, path.stat().st_mtime))
    except (OSError, TypeError, ValueError):
        return None
    return {
        **item,
        'path': str(path.resolve()),
        'sidecar': str(sidecar.resolve()),
        'saved_at': saved,
        'source': str(sidecar.parent.resolve()),
        'imported': True,
    }


def newest_external_checkpoint(schemas):
    """Return the newest valid external checkpoint, refreshed on a short TTL."""
    roots, latest_only, refresh_seconds = _configuration()
    key = (roots, tuple(schemas), latest_only)
    now = time.monotonic()
    with _LOCK:
        cached = _CACHE.get(key)
        if cached and now - cached['time'] < refresh_seconds:
            return dict(cached['value']) if cached['value'] else None
        candidates = []
        for root in roots:
            for sidecar in root.rglob('checkpoint-*.json'):
                item = _candidate(sidecar, schemas)
                if item is not None:
                    candidates.append(item)
        candidates.sort(key=lambda item: (item['saved_at'], item['updates']), reverse=True)
        value = candidates[0] if candidates and latest_only else None
        _CACHE.clear()
        _CACHE[key] = {'time': now, 'value': dict(value) if value else None}
        return dict(value) if value else None


def external_engine_item(schemas):
    item = newest_external_checkpoint(schemas)
    if item is None:
        return None
    source = Path(item['source'])
    item.update(
        engine=TRANSFORMER_ENGINE,
        label=f"自动导入 · {source.parent.name}/{source.name} · "
              f"第 {item['next_epoch']} 轮 / Batch {item['next_batch']} · {item['updates']} 次更新",
    )
    return item
