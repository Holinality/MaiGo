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


def validation_for_resume(checkpoint, path):
    """Use only validation results that existed at this snapshot's cursor."""
    path = Path(path)
    epoch, batch = checkpoint['next_epoch'], checkpoint['next_batch']
    total, tokens = checkpoint.get('train_loss_sum', 0), checkpoint.get('train_tokens', 0)
    info = read(path.with_suffix('.json'))
    pending = checkpoint.get('pending_validation')
    if pending:
        if info.get('file') == path.name and info.get('validated_epoch') == pending['epoch']:
            return epoch, batch, total, tokens, info['validation_state']
        return (pending['epoch'], pending['batches'], pending['loss_sum'], pending['tokens'],
                checkpoint['validation_state'])
    if 'validation_state' in checkpoint:
        return epoch, batch, total, tokens, checkpoint['validation_state']
    # Older weights predate per-snapshot validation state. History may also
    # include later epochs if the user intentionally chose an earlier weight.
    state = {}
    last_completed = 0
    try:
        with (path.parent/'history.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if last_completed < row.get('epoch', 0) < epoch and row.get('best_validation_loss') is not None:
                    state = row
                    last_completed = row['epoch']
    except FileNotFoundError:
        pass
    if not state:
        for best_info in (info, read(path.parent/'best.json')):
            if best_info.get('selection_score') is not None and 0 < best_info.get('best_epoch', 0) < epoch:
                state = dict(best_validation_loss=best_info['selection_score'], best_epoch=best_info['best_epoch'],
                             bad_validation_epochs=epoch-1-best_info['best_epoch'])
                break
    return epoch, batch, total, tokens, state


def finish_validation(checkpoint, epoch, state):
    """Advance the immutable weight's resume cursor only after validation."""
    from v3_worker import atomic
    path = Path(checkpoint)
    sidecar = path.with_suffix('.json')
    info = read(sidecar)
    if not info.get('complete') or info.get('file') != path.name or info.get('next_epoch') != epoch:
        raise ValueError('验证记录与检查点不匹配')
    info.update(next_epoch=epoch+1, next_batch=0, validated_epoch=epoch, validation_state=state)
    atomic(sidecar, info)


def hand_reach_validation(path, checkpoint):
    """Expose only measurements made on these exact epoch-end weights."""
    import math
    from context_objective_version import HAND_REACH_MARGIN, HAND_REACH_OBJECTIVE
    if checkpoint.get('objective_version') != HAND_REACH_OBJECTIVE:
        return {}
    epoch = (checkpoint.get('pending_validation') or {}).get('epoch')
    if epoch is None:
        return {}
    path = Path(path)
    info = read(path.with_suffix('.json'))
    if (not isinstance(info, dict) or info.get('complete') is not True or
            info.get('file') != path.name or info.get('size') != path.stat().st_size or
            info.get('updates') != checkpoint.get('updates') or info.get('validated_epoch') != epoch or
            info.get('objective_version') != HAND_REACH_OBJECTIVE):
        return {}
    state = info.get('validation_state')
    reach = state.get('hand_reach') if isinstance(state, dict) else None
    if not isinstance(reach, dict):
        return {}
    wins, pairs, windows = (reach.get(key) for key in ('wins', 'pairs', 'windows'))
    loss = reach.get('loss')
    if (any(type(n) is not int for n in (wins, pairs, windows)) or not 0 <= wins <= pairs
            or not 1 <= windows <= pairs or type(loss) not in (float, int)
            or not math.isfinite(loss) or loss < 0):
        return {}
    enabled = wins * 2 > pairs and loss < math.log1p(math.exp(HAND_REACH_MARGIN))
    return dict(wins=wins, pairs=pairs, windows=windows, loss=loss, enabled=enabled)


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
    info = {key: value.get(key) for key in ('schema', 'model_version', 'model_name', 'model_family', 'model_revision', 'next_epoch', 'next_batch', 'updates',
                                          'cache', 'catalog_audit', 'catalog_sha256', 'training_layout',
                                          'objective_version', 'reference_policy', 'initialized_from',
                                          'learning_profile','enhanced_updates','sustain_active_windows','teacher_decay_epochs',
                                          'audio_padding_policy','plan_context_policy','plan_context_updates','geometry_policy',
                                          'causal_prefix_policy','lr_schedule','warmup_fraction','min_lr_ratio',
                                          'early_stopping_patience','lr_total_updates',
                                          'mert_audio_schema','mert_model','mert_revision','mert_features','mert_rate',
                                          'mert_bar_alignment')}
    if 'mert_local_model_sha256' in value:
        info['mert_local_model_sha256'] = value['mert_local_model_sha256']
    info.update(file=target.name, complete=True, size=target.stat().st_size,
                saved_at=time.time(), managed=True)
    if value.get('pending_validation'):
        pending = value['pending_validation']
        info.update(next_epoch=pending['epoch'], next_batch=pending['batches'])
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
