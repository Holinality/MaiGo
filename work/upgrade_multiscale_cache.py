"""Upgrade a complete 0.4.1 semantic cache without decoding audio again.

The source cache is read-only. Audio arrays are hardlinked (or copied when
hardlinks are unavailable); every plan NPZ is freshly computed in the new
cache. Completion is published only after all files are present.
"""
import json
import os
from pathlib import Path
import shutil
import numpy as np

from chart_schema_v2 import read_text
from chart_schema_v3 import parse_chart,SCHEMA,ALPHABET
from dataset_v2 import SR,HOP
from musical_structure import summarize,MULTISCALE_AUDIO_SCHEMA
from structure_analyzer_v041 import ANALYZER


def upgrade(source,target,progress=None,control=None):
    source,target=Path(source).resolve(),Path(target).resolve()
    if source==target or source in target.parents or target in source.parents:
        raise ValueError('升级目标必须与源缓存完全分离')
    schema=json.loads((source/'schema.json').read_text(encoding='utf-8'))
    if not schema.get('complete') or schema.get('schema')!=SCHEMA or schema.get('alphabet')!=ALPHABET:
        raise ValueError('源缓存不完整或不是 MCT 语法缓存')
    if schema.get('semantic_structure')!=ANALYZER or schema.get('bar_audio_schema','bar-mean80-v1')!='bar-mean80-v1':
        raise ValueError('只能从完整 0.4.1 语义 80 维缓存升级；0.4.3 缓存不能重复升级')
    if target.exists() and any(target.iterdir()):raise ValueError('升级目标必须是新的空目录，不覆盖旧缓存')
    rows=[json.loads(line) for line in (source/'index.jsonl').read_text(encoding='utf-8').splitlines()]
    if not rows:raise ValueError('源缓存无训练窗口')
    jobs={};arrays=set();charts=set();structures=set()
    for row in rows:
        for key in ('plan_file','audio_file','audio_sha256'):
            value=row[key]
            if not value or Path(value).name!=value or value in ('.','..'):
                raise ValueError('缓存索引含非法文件名：'+key)
        jobs.setdefault(row['plan_file'],row)
        arrays.add(row['audio_file']);arrays.add(row['audio_sha256']+'.global.npy')
        charts.add(row['chart']);structures.add(row.get('structure_file'))
    for name in arrays:
        if not (source/name).is_file():raise FileNotFoundError('源缓存缺少音频特征：'+str(source/name))
    for chart in charts:
        if not Path(chart).is_file():raise FileNotFoundError('原官谱已移动或缺失：'+str(chart))
    for structure in structures:
        if not structure or not Path(structure).is_file():raise FileNotFoundError('源段落标注缺失：'+str(structure))
    target.mkdir(parents=True,exist_ok=True)
    new_schema=dict(schema,complete=False,bar_audio_schema=MULTISCALE_AUDIO_SCHEMA,
                    feature='64 mel + 12 chroma + onset/rms/centroid/zcr; ordered quarter-bar 8x4',
                    upgraded_from=str(source))
    (target/'schema.json').write_text(json.dumps(new_schema,ensure_ascii=False,indent=2),encoding='utf-8')
    for index,name in enumerate(sorted(arrays),1):
        if control:control()
        src=source/name;dst=target/name
        try:os.link(src,dst)
        except OSError:shutil.copy2(src,dst)
        if progress and index%100==0:progress(dict(stage='cache-upgrade-audio',batch=index,batches=len(arrays)))
    text_cache={};total=len(jobs)
    for index,(name,row) in enumerate(sorted(jobs.items()),1):
        if control:control()
        chart=row['chart'];audio_file=row['audio_file']
        if chart not in text_cache:text_cache[chart]=read_text(Path(chart))
        structure_file=Path(row['structure_file'])
        structure=json.loads(structure_file.read_text(encoding='utf-8'))
        if structure.get('analyzer')!=ANALYZER:raise ValueError('源段落分析版本不匹配：'+str(structure_file))
        cells=parse_chart(text_cache[chart],int(row['difficulty']))
        # Windows cannot release temporary caches while a memmap remains open.
        # The OS page cache still makes reopening per chart inexpensive.
        audio=np.load(source/audio_file,mmap_mode='r',allow_pickle=False)
        try:
            plan=summarize(cells,audio,SR,HOP,structure['segments'],multiscale=True)
        finally:
            audio._mmap.close()
        np.savez_compressed(target/name,**plan)
        if progress and (index%20==0 or index==total):
            progress(dict(stage='cache-upgrade-plans',batch=index,batches=total,current=str(chart)))
    for name in ('index.jsonl','official_profiles.json','train_profiles.json','failures.json','issue_summary.json','issues.jsonl'):
        if (source/name).is_file():shutil.copy2(source/name,target/name)
    new_schema['complete']=True
    (target/'schema.json').write_text(json.dumps(new_schema,ensure_ascii=False,indent=2),encoding='utf-8')
    return dict(cache=str(target),windows=len(rows),plans=total,audio_arrays=len(arrays),upgraded_from=str(source))
