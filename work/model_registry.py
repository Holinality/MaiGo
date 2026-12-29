"""Named model releases and an explicitly validated default.

Names such as Anon are independent of the application and checkpoint schemas.
Training creates candidates. Only promote() can switch the default after a
held-out and real-generation comparison bound to the exact checkpoint bytes.
"""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

SCHEMA = 'maigo-model-registry-1'
COMPARISON_SCHEMA = 'maigo-baseline-comparison-1'
NAME = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,63}\Z')
REVISION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z')


def is_generation_only(item):
    """Shared by catalog metadata and the actual training checkpoint loader."""
    return (bool(item.get('generation_only')) or item.get('song_planner_schema') is not None
            or item.get('song_planner') is not None)


def require_training_checkpoint(item):
    if is_generation_only(item):
        raise ValueError('该模型仅用于生成，续训或后训练请选择原始训练检查点')


def registry_path(root):
    return Path(root) / 'models' / 'registry.json'


def _read(root):
    path = registry_path(root)
    if not path.exists():
        return dict(schema=SCHEMA, models={}, default=None, history=[])
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or value.get('schema') != SCHEMA or not isinstance(value.get('models'), dict):
        raise ValueError('模型注册表格式不受支持')
    return value


def _atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix=path.name+'.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


@lru_cache(maxsize=64)
def _cached_sha(path, size, modified, changed):
    # Status refreshes run every two seconds. Hash immutable snapshots only
    # once per filesystem identity; promotion always performs a fresh hash.
    return sha256(path)


def _current_sha(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _cached_sha(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _key(name, revision):
    if not isinstance(name, str) or NAME.fullmatch(name) is None:
        raise ValueError('模型名称应由字母、数字、下划线或连字符组成，并以字母开头')
    if not isinstance(revision, str) or REVISION.fullmatch(revision) is None:
        raise ValueError('模型修订号无效')
    return name.casefold() + '@' + revision


def _resolve(root, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (Path(root)/path).resolve()


def _portable(root, path):
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)


def register_candidate(root, name, checkpoint, *, model_family=None, revision='default', metadata=None):
    """Register an immutable trained snapshot without selecting it by default."""
    key = _key(name, revision)
    family = model_family or name
    _key(family, revision)
    path = Path(checkpoint).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError('候选模型文件不存在或为空')
    value = _read(root)
    digest = sha256(path)
    old = value['models'].get(key)
    if old:
        if old.get('checkpoint_sha256') != digest:
            raise ValueError('此模型修订号已绑定另一份权重，请使用新的修订号')
        return deepcopy(old)
    entry = dict(id=key, model_name=name, model_family=family, revision=revision,
                 checkpoint=_portable(root, path), checkpoint_sha256=digest,
                 checkpoint_size=path.stat().st_size, state='candidate',
                 registered_at=time.time(), metadata=dict(metadata or {}))
    value['models'][key] = entry
    _atomic(registry_path(root), value)
    return deepcopy(entry)


def _validate_entry(root, entry, *, fresh=False):
    if not isinstance(entry,dict):
        raise ValueError('模型注册项必须是 JSON 对象')
    checkpoint = _resolve(root, entry['checkpoint'])
    digest = sha256(checkpoint) if fresh else _current_sha(checkpoint)
    if digest != entry['checkpoint_sha256']:
        raise ValueError('模型权重与注册摘要不一致')
    if entry.get('state') == 'validated':
        report = _resolve(root, entry['comparison_report'])
        report_digest = sha256(report) if fresh else _current_sha(report)
        if report_digest != entry['comparison_sha256']:
            raise ValueError('模型验证报告已改变')
    return {**entry, 'path': str(checkpoint)}


def promote(root, name, report_path, *, revision='default'):
    """Atomically select a candidate only after independent comparisons pass."""
    key = _key(name, revision)
    value = _read(root)
    if key not in value['models']:
        raise ValueError('请先注册候选模型')
    entry = _validate_entry(root, value['models'][key], fresh=True)
    report_path = Path(report_path).resolve()
    report = json.loads(report_path.read_text(encoding='utf-8'))
    if not isinstance(report,dict):
        raise ValueError('模型验证报告必须是 JSON 对象')
    comparisons = report.get('comparisons', {})
    if not isinstance(comparisons,dict):
        raise ValueError('模型验证报告缺少有效对照结果')
    heldout = comparisons.get('heldout', {})
    generation = comparisons.get('generation', {})
    if not isinstance(heldout,dict) or not isinstance(generation,dict):
        raise ValueError('模型验证报告的对照结果必须是 JSON 对象')
    if (report.get('schema') != COMPARISON_SCHEMA or report.get('passed') is not True
            or heldout.get('passed') is not True or generation.get('passed') is not True):
        raise ValueError('必须同时通过保留集验证和真实谱面生成对照')
    candidate = _resolve(root, report['candidate_checkpoint'])
    baseline = _resolve(root, report['baseline_checkpoint'])
    if candidate != Path(entry['path']) or report.get('candidate_sha256') != entry['checkpoint_sha256']:
        raise ValueError('验证报告未绑定此候选权重')
    if any(part.get('candidate_sha256') != entry['checkpoint_sha256'] for part in (heldout, generation)):
        raise ValueError('保留集验证或生成对照未绑定此候选权重')
    initial = _resolve(root, heldout['initial_checkpoint'])
    if (not initial.is_file() or initial == candidate
            or sha256(initial) != heldout.get('initial_sha256')
            or heldout['initial_sha256'] == entry['checkpoint_sha256']):
        raise ValueError('保留集对照的初始模型不存在或摘要不匹配')
    if not baseline.is_file() or candidate == baseline:
        raise ValueError('对照基准必须是实际存在的另一份模型')
    baseline_digest = sha256(baseline)
    if baseline_digest != report.get('baseline_sha256') or baseline_digest == entry['checkpoint_sha256']:
        raise ValueError('对照基准摘要不匹配或与候选权重相同')
    previous = value.get('default')
    entry.pop('path', None)
    entry.update(state='validated', comparison_report=_portable(root, report_path),
                 comparison_sha256=sha256(report_path), baseline_checkpoint=_portable(root, baseline),
                 baseline_sha256=baseline_digest, promoted_at=time.time())
    value['models'][key] = entry
    value['default'] = key
    if previous != key:
        value.setdefault('history', []).append(dict(action='promote', previous=previous,
                                                   default=key, at=time.time()))
    _atomic(registry_path(root), value)
    return deepcopy(entry)


def rollback(root):
    """Restore the prior named default, or the legacy planner on first rollback."""
    value = _read(root)
    events = value.get('history', [])
    last = next((event for event in reversed(events) if event.get('action') == 'promote'), None)
    if not last or value.get('default') != last.get('default'):
        raise ValueError('没有可回退的默认模型切换')
    previous = last.get('previous')
    if previous is not None:
        entry = value['models'].get(previous)
        if not entry or entry.get('state') != 'validated':
            raise ValueError('原默认模型已不可用')
        _validate_entry(root, entry, fresh=True)
    old = value['default']
    value['default'] = previous
    value.setdefault('history', []).append(dict(action='rollback', previous=old,
                                               default=previous, at=time.time()))
    _atomic(registry_path(root), value)
    return deepcopy(value['models'].get(previous))


def named_models(root):
    """Return valid registered snapshots; missing/corrupt files never become defaults."""
    value = _read(root)
    result = []
    for key, entry in value['models'].items():
        try:
            item = _validate_entry(root, entry)
        except (OSError, ValueError, KeyError):
            continue
        item['is_default'] = bool(key == value.get('default') and item.get('state') == 'validated')
        result.append(item)
    return result


def decorate_checkpoints(root, checkpoints):
    """Keep engine/schema eligibility at the caller and add names to known snapshots."""
    try:
        named = {str(Path(item['path']).resolve()).casefold(): item for item in named_models(root)}
    except (OSError, ValueError, KeyError):
        named = {}
    result = []
    for source in checkpoints:
        item = dict(source)
        # A sidecar is not allowed to grant itself default status.
        item.pop('is_default',None)
        entry = named.get(str(Path(item['path']).resolve()).casefold())
        model_name = (entry or {}).get('model_name') or item.get('model_name')
        if model_name:
            item['model_name'] = model_name
            item['model_family'] = (entry or {}).get('model_family') or item.get('model_family') or model_name
            item['model_revision'] = (entry or {}).get('revision') or item.get('model_revision')
            item['is_default'] = bool(entry and entry.get('is_default'))
            state = '默认基准' if item['is_default'] else ('已验证' if entry and entry.get('state') == 'validated' else '候选模型')
            prefix = f"{model_name} · {state} · "
            old_label = item.get('label', '')
            item['label'] = old_label if old_label.startswith(prefix) else prefix + old_label
        result.append(item)
    return sorted(result, key=lambda item: (bool(item.get('is_default')), bool(item.get('model_name'))), reverse=True)


def default_checkpoint(checkpoints):
    return next((item['path'] for item in checkpoints if item.get('is_default')), '')
