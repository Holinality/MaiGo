"""Verify each indexed feature once before starting a MERT training job."""
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from chart_schema_v3 import ALPHABET, EOS, SCHEMA, VOCAB_SIZE
from mert_audio import FEATURE_RATE, GLOBAL_FRAMES, HIDDEN_SIZE, validate_schema
from musical_structure import MULTISCALE_AUDIO_SCHEMA, MULTISCALE_AUDIO_WIDTH, PLAN_FIELDS
from structure_analyzer_v041 import LABELS


def _audio(path, width, frames=None):
    values = np.load(path, mmap_mode='r', allow_pickle=False)
    if (values.ndim != 2 or values.shape[1] != width or not len(values)
            or (frames is not None and len(values) != frames) or values.dtype.kind != 'f'):
        raise ValueError(f'{path.name} 特征形状或类型错误：{values.shape} {values.dtype}')
    for start in range(0, len(values), 4096):
        if not np.isfinite(values[start:start + 4096]).all():
            raise ValueError(f'{path.name} 含非有限音频特征')
    return len(values)


def _plan(path):
    shapes = {'bar_audio': (MULTISCALE_AUDIO_WIDTH,), 'plan_target': (len(PLAN_FIELDS),),
              'rhythm_target': (16,), 'plan_valid': (), 'section_roles': (),
              'bar_times': (2,), 'mert_bar_audio': (HIDDEN_SIZE,)}
    with np.load(path, allow_pickle=False) as data:
        bars = len(data['plan_valid'])
        for name, tail in shapes.items():
            values = data[name]
            if bars == 0 or values.shape != (bars, *tail) or not np.isfinite(values).all():
                raise ValueError(f'{path.name} 的 {name} 小节数据无效')
            if name == 'section_roles' and (values.dtype.kind not in 'iu' or values.min() < 0 or values.max() >= len(LABELS)):
                raise ValueError(f'{path.name} 含未知段落标签')
            if name == 'bar_times' and np.any(values[:, 1] < values[:, 0]):
                raise ValueError(f'{path.name} 小节起止时间颠倒')


def verify_training_cache(cache, report=None):
    root = Path(cache)
    schema = json.loads((root/'schema.json').read_text(encoding='utf-8'))
    validate_schema(schema)
    if (not schema.get('complete') or schema.get('schema') != SCHEMA or schema.get('alphabet') != ALPHABET
            or schema.get('bar_audio_schema') != MULTISCALE_AUDIO_SCHEMA):
        raise ValueError('MERT 切片未完成或事件词表、小节音频版本不匹配')
    audio, plans, splits = {}, set(), Counter()
    total = 0
    last_update = 0.
    with (root/'index.jsonl').open(encoding='utf-8') as stream:
        for number, line in enumerate(stream, 1):
            now = time.monotonic()
            if report is not None and (number == 1 or now - last_update >= .5):
                report.control()
                report.update(stage='cache_verify', batch=number-1, batches=schema.get('windows'),
                              message=f'正在核验切片、音频和小节标注，已查 {len(audio)} 首音频')
                last_update = now
            chart = ''
            try:
                row = json.loads(line)
                chart = row['chart']
                song, split = row['audio_sha256'], row['split']
                if split not in ('train', 'validation', 'test'):
                    raise ValueError(f'未知切片分组 {split}')
                identity = (split, row['audio_file'], row['mert_file'], row['mert_global_file'], row['audio_frames'])
                if song in audio:
                    expected, mert_frames = audio[song]
                    if identity != expected:
                        raise ValueError('同一音频被分入多个集合或引用了不同的特征')
                else:
                    _audio(root/row['audio_file'], 80, row['audio_frames'])
                    _audio(root/(song+'.global.npy'), 80)
                    mert_frames = _audio(root/row['mert_file'], HIDDEN_SIZE)
                    _audio(root/row['mert_global_file'], HIDDEN_SIZE, GLOBAL_FRAMES)
                    audio[song] = identity, mert_frames
                plan = row['plan_file']
                if plan not in plans:
                    _plan(root/plan)
                    plans.add(plan)
                start, end = float(Fraction(row['start'])), float(Fraction(row['end']))
                if not (end > start and end > 0 and (start-2)*FEATURE_RATE < mert_frames):
                    raise ValueError('切片时间范围没有对应音频')
                tokens = row['tokens']
                if (not tokens or tokens[-1] != EOS or len(tokens) > schema['max_tokens']
                        or min(tokens) < EOS or max(tokens) >= VOCAB_SIZE):
                    raise ValueError('事件序列不符合缓存词表或长度上限')
                if any(not 0 <= pos < len(tokens) or not 3 <= token < VOCAB_SIZE or tokens[pos] == token
                       for pos, token in row['forbidden_tokens']):
                    raise ValueError('禁用落点标注越界或与目标音符冲突')
                splits[split] += 1
                total += 1
            except (KeyError, IndexError, TypeError, OSError, ValueError, EOFError,
                    OverflowError, ZeroDivisionError, zipfile.BadZipFile) as exc:
                raise ValueError(f'缓存索引第 {number} 行（{chart}）：{exc}') from exc
    if (not splits['train'] or not splits['validation'] or schema['windows'] != total
            or any(splits[key] != schema['splits'].get(key, 0) for key in ('train','validation','test'))):
        raise ValueError(f'缓存索引与清单不一致或训练/验证集为空：{dict(splits)}，共 {total} 段')
    result = dict(windows=total, songs=len(audio), plans=len(plans), splits=dict(splits))
    if report is not None:
        report.update(stage='cache_verify', batch=total, batches=total, cache_audit=result,
                      message=f'已核验 {total} 段、{len(audio)} 首音频、{len(plans)} 份小节标注')
    return result
