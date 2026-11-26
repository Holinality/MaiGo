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


def best(folder):
    value = read(Path(folder) / 'best.json')
    path = Path(value.get('checkpoint', ''))
    return value if path.is_file() else {}


def mark_best(folder, checkpoint, score, epoch, basis='validation_token_cross_entropy'):
    """Mark a retained snapshot without duplicating its model tensors."""
    from v3_worker import atomic
    folder = Path(folder)
    checkpoint = Path(checkpoint)
    sidecar = checkpoint.with_suffix('.json')
    info = read(sidecar)
    if not info.get('complete') or info.get('file') != checkpoint.name or not checkpoint.is_file():
        raise ValueError('Cannot mark an incomplete checkpoint as best')
    for other in folder.glob('checkpoint-*.json'):
        if other == sidecar:
            continue
        value = read(other)
        if value.get('is_best'):
            value.pop('is_best', None)
            value.pop('selection_score', None)
            value.pop('best_epoch', None)
            value.pop('best_basis', None)
            atomic(other, value)
    value = float(score)
    info.update(is_best=True, selection_score=value, best_epoch=int(epoch), best_basis=basis)
    atomic(sidecar, info)
    payload = dict(checkpoint=str(checkpoint.resolve()), sidecar=str(sidecar.resolve()),
                   file=checkpoint.name, selection_score=value, best_epoch=int(epoch),
                   best_basis=basis, updated=time.time())
    atomic(folder / 'best.json', payload)
    return payload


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
    info = {key: value.get(key) for key in ('schema', 'model_version', 'next_epoch', 'next_batch', 'updates',
                                          'cache', 'catalog_audit', 'catalog_sha256', 'training_layout',
                                          'objective_version', 'reference_policy', 'initialized_from',
                                          'learning_profile','enhanced_updates','sustain_active_windows','teacher_decay_epochs',
                                          'audio_padding_policy','plan_context_policy','plan_context_updates','geometry_policy',
                                          'causal_prefix_policy','lr_schedule','warmup_fraction','min_lr_ratio',
                                          'early_stopping_patience','lr_total_updates',
                                          'mert_audio_schema','mert_model','mert_revision','mert_features','mert_rate',
                                          'mert_bar_alignment')}
    info.update(file=target.name, complete=True, size=target.stat().st_size,
                saved_at=time.time(), managed=True)
    atomic(target.with_suffix('.json'), info)
    # Keep three committed snapshots per new job. Never remove legacy files,
    # imported recovery checkpoints or any file outside this exact directory.
    for old in records(folder)[3:]:
        if old.get('managed') and not old.get('is_best'):
            try:
                Path(old['path']).unlink()
                Path(old['sidecar']).unlink()
            except OSError:
                pass  # A reader can hold an older snapshot without breaking training.
    return target.resolve()
