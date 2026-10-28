"""Immutable V4 snapshots: readers never lock the next save target."""
import json
import os
import time
import uuid
from pathlib import Path


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def records(folder):
    folder = Path(folder)
    result = []
    for sidecar in folder.glob('checkpoint-*.json'):
        item = read(sidecar)
        path = folder / item.get('file', '')
        if (path.parent == folder and item.get('complete') and path.is_file()
                and path.stat().st_size == item.get('size')):
            result.append({**item, 'path': str(path.resolve()), 'sidecar': str(sidecar)})
    return sorted(result, key=lambda x: (x.get('updates', 0), x.get('next_epoch', 0),
                                       x.get('next_batch', 0), x.get('saved_at', 0)), reverse=True)


def latest(folder):
    items = records(folder)
    if items:
        return Path(items[0]['path'])
    legacy = Path(folder) / 'latest.pt'
    return legacy if legacy.is_file() else None


def save(value, folder):
    import torch
    from v3_worker import atomic
    folder = Path(folder)
    stem = f"checkpoint-u{value['updates']:09d}-{uuid.uuid4().hex}"
    partial = folder / (stem + '.partial')
    target = folder / (stem + '.pt')
    # Unique file + fsync before publication. A failed write cannot alter a
    # previous valid snapshot; partial files are deliberately never offered.
    with partial.open('xb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    for attempt in range(8):
        try:
            os.replace(partial, target)
            break
        except OSError as exc:
            if not isinstance(exc, PermissionError) and getattr(exc, 'winerror', 0) not in (5, 32, 33):
                raise
            if attempt == 7:
                raise
            time.sleep(min(.05 * 2 ** attempt, .5))
    info = {key: value.get(key) for key in ('schema', 'next_epoch', 'next_batch', 'updates',
                                          'cache', 'catalog_audit', 'catalog_sha256', 'training_layout',
                                          'objective_version', 'reference_policy', 'initialized_from',
                                          'learning_profile','enhanced_updates','sustain_active_windows','teacher_decay_epochs',
                                          'audio_padding_policy','plan_context_policy','plan_context_updates','geometry_policy')}
    info.update(file=target.name, complete=True, size=target.stat().st_size,
                saved_at=time.time(), managed=True)
    atomic(target.with_suffix('.json'), info)
    # Keep three committed snapshots per new job. Never remove legacy files,
    # imported recovery checkpoints or any file outside this exact directory.
    for old in records(folder)[3:]:
        if old.get('managed'):
            try:
                Path(old['path']).unlink()
                Path(old['sidecar']).unlink()
            except OSError:
                pass  # A reader can hold an older snapshot without breaking training.
    return target.resolve()
