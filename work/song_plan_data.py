"""Read one whole-song DX plan per chart difficulty from the existing windows."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

from mert_audio import HIDDEN_SIZE
from musical_structure import MULTISCALE_AUDIO_WIDTH, PLAN_FIELDS
from reference_context_v4 import chart_key_resolver
from section_labels_v043 import normalize
from structure_analyzer_v041 import LABELS, align


SPLITS = ('train', 'validation', 'test')
SHAPES = {
    'bar_audio': (MULTISCALE_AUDIO_WIDTH,), 'mert_bar_audio': (HIDDEN_SIZE,),
    'bar_times': (2,), 'section_roles': (), 'plan_valid': (),
    'plan_target': (len(PLAN_FIELDS),), 'rhythm_target': (16,),
}


def _plans(root, snapshot, selected):
    resolve = chart_key_resolver()
    labels = {(resolve(row['chart']), row['difficulty']): row for row in snapshot['charts']
              if row['status'] in ('verified', 'weak') and row['chart_type'] == 'dx'}
    groups, charts, plans = {}, {}, {}
    # Scan every split before yielding even the first sample. A leak may be in
    # the last window or an unlabelled difficulty of a held-out song.
    with (root / 'index.jsonl').open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            split = row['split']
            digest = row.get('audio_sha256')
            if split not in SPLITS or not isinstance(digest, str) or not digest.strip():
                raise ValueError(f'index.jsonl 第 {number} 行的分组或音频摘要无效')
            digest = digest.strip().lower()
            if groups.setdefault(digest, split) != split:
                raise ValueError(f'同一音频被分入多个集合：{digest}')
            if split not in selected:
                continue
            key = resolve(row['chart']), row['difficulty']
            label = labels.get(key)
            if label is None or (split == 'train' and not label.get('quality_weight', 1) > 0):
                continue
            name = row['plan_file']
            identity = (digest, name, row.get('audio_frames'), bool(row.get('manual_structure')))
            if key in charts:
                if charts[key] != identity:
                    raise ValueError(f'同谱不同窗口的整曲数据冲突：{name}')
                continue
            charts[key] = identity
            level = float(label['constant'])
            if not math.isfinite(level):
                raise ValueError(f'谱面定数无效：{name}')
            if not name or Path(name).name != name or not name.endswith('.plan.npz'):
                raise ValueError(f'整曲缓存文件名无效：{name}')
            if name in plans:
                raise ValueError(f'不同谱面引用了同一整曲缓存：{name}')
            plans[name] = (key, identity, split, level)
    return plans


def _arrays(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in SHAPES}
    valid = arrays['plan_valid']
    if valid.ndim != 1 or not len(valid):
        raise ValueError(f'{path.name} 缺少有效小节序列')
    for name, tail in SHAPES.items():
        values = arrays[name]
        if (values.shape != (len(valid), *tail) or values.dtype.kind not in 'buif'
                or not np.isfinite(values).all()):
            raise ValueError(f'{path.name} 的 {name} 小节数据无效')
    roles, times = arrays['section_roles'], arrays['bar_times']
    if roles.dtype.kind not in 'iu' or roles.min() < 0 or roles.max() >= len(LABELS):
        raise ValueError(f'{path.name} 含未知段落标签')
    if np.any(times[:, 1] < times[:, 0]):
        raise ValueError(f'{path.name} 小节起止时间颠倒')
    return arrays


def _read_plan(root, name, skip):
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError(f'整曲数据位于缓存目录之外：{name}')
    if skip:
        # The caller already has the features, but their source must still
        # be a real, in-cache file. Do not reopen its compressed arrays.
        if not path.is_file():
            raise FileNotFoundError(path)
        return None
    return _arrays(path)


def _ordered_plans(root, plans, skipped):
    if len(plans) < 4:
        for name in plans:
            yield name, _read_plan(root, name, name in skipped)
        return
    # Executor.map submits the complete catalog on Python 3.11. Bound the
    # number of decoded arrays retained while the next batch is consumed.
    # Resolve futures in index order so failures and examples stay ordered.
    pending = deque()
    with ThreadPoolExecutor(max_workers=4, thread_name_prefix='song-plan') as pool:
        for name in plans:
            pending.append((name, pool.submit(_read_plan, root, name, name in skipped)))
            if len(pending) >= 8:
                key, job = pending.popleft()
                yield key, job.result()
        while pending:
            key, job = pending.popleft()
            yield key, job.result()


def songs(cache, audit, splits=SPLITS, *, skip_plan_files=None):
    """Yield eligible plans in index order after checking every audio split.

    Only skip filenames backed by previously verified features from the
    same cache and annotations. Skips never exempt a row from index checks.
    """
    root = Path(cache).resolve()
    selected = {splits} if isinstance(splits, str) else set(splits)
    if selected.difference(SPLITS):
        raise ValueError(f'未知切片分组：{selected.difference(SPLITS)}')
    snapshot = json.loads(Path(audit).read_text(encoding='utf-8-sig'))
    annotations = snapshot.get('section_annotations', {})
    plans = _plans(root, snapshot, selected)
    skipped = ({skip_plan_files} if isinstance(skip_plan_files, str)
               else frozenset(skip_plan_files if skip_plan_files is not None else ()))
    for name, arrays in _ordered_plans(root, plans, skipped):
        (chart, difficulty), (digest, _, frames, manual), split, level = plans[name]
        if chart in annotations:
            from dataset_v2 import HOP, SR
            sections = normalize(annotations[chart]['segments'], frames * HOP / SR)
            if arrays is not None:
                arrays['section_roles'] = align(sections, arrays['bar_times'])
        elif manual:
            raise ValueError(f'{chart} 的人工段落标注已移除，请重新切片')
        if arrays is None:
            continue
        yield dict(split=split, audio_sha256=digest, plan_file=name, level=level,
                   difficulty=int(difficulty), **arrays)
