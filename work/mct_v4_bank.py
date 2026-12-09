"""Build a versioned phrase bank, reusing verified V3 audio features only.

Raw maidata files are parsed again (not quantised/re-tokenised audio). Every
exclusion is reported. Nothing in the old caches or original songs is modified.
"""
from __future__ import annotations
from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from chart_catalog import AUDIT_SCHEMA, chart_fingerprint
from chart_schema_v2 import discover_difficulties, field, level_value, read_text
from chart_schema_v3 import parse_chart
from mct_v4_core import (SCHEMA, FIELDS, SR, HOP, atomic_json, audio_context,
                         metrics, object_tail, phrase_events, fingerprint)


def hash_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def connect(path):
    db = sqlite3.connect(str(path))
    db.execute('PRAGMA journal_mode=WAL')
    return db


def build(source, cache, output, *, catalog_audit=None, limit=0, progress=lambda **kw: None, control=lambda: None):
    source, cache, output = map(Path, (source, cache, output))
    summary = json.loads((cache/'schema.json').read_text(encoding='utf-8'))
    if not summary.get('complete'):
        raise ValueError('所选旧音频缓存未完成；不会静默重新采音')
    if output.exists():
        raise FileExistsError('配置库已存在；训练直接复用，重建请选新目录')
    if not catalog_audit or not Path(catalog_audit).is_file():
        raise ValueError('配置库 V2 必须提供标准/DX 与真实定数核对快照')
    catalog_path=Path(catalog_audit)
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    if catalog.get('schema') != AUDIT_SCHEMA:
        raise ValueError('配置库需要含官谱指纹的核对报告，请使用 chart_catalog.py --official-source 重新核对')
    verified={(str(Path(r['chart']).resolve()).casefold(),r['difficulty']):r
              for r in catalog.get('charts',[]) if r.get('status')=='verified' and r.get('chart_sha256')}
    if not verified:raise ValueError('定数核对报告没有通过内容核对的官谱，请检查 --official-source')
    profiles = json.loads((cache/'official_profiles.json').read_text(encoding='utf-8'))
    splits = {p['audio_sha256']: p['split'] for p in profiles}
    paths = sorted(source.rglob('maidata.txt'))
    if limit:
        paths = paths[:limit]
    output.mkdir(parents=True)
    db = connect(output/'phrases.sqlite')
    db.executescript('''
        CREATE TABLE phrases(id INTEGER PRIMARY KEY, song TEXT NOT NULL, split TEXT NOT NULL, chart_type TEXT NOT NULL,
          difficulty INTEGER, level REAL, bpm REAL, beats REAL, start REAL, entry_clear INTEGER,
          motif TEXT, events TEXT, x BLOB, y BLOB, designer TEXT, source_chart TEXT);
        CREATE INDEX phrase_split ON phrases(split, chart_type, level, beats);
        CREATE TABLE offset_phrases(id INTEGER PRIMARY KEY, song TEXT NOT NULL, chart_type TEXT NOT NULL,
          difficulty INTEGER, level REAL, bpm REAL, start REAL, motif TEXT, events TEXT, y BLOB,
          designer TEXT, source_chart TEXT);
        CREATE INDEX phrase_offset_selection ON offset_phrases(chart_type, difficulty, level);
        CREATE TABLE charts(song TEXT, chart_type TEXT, difficulty INTEGER, level REAL, split TEXT, metrics TEXT);
        CREATE TABLE risks(id INTEGER PRIMARY KEY, features BLOB, label REAL, kind TEXT, report TEXT);
    ''')
    counts = Counter(offset_phrases=0); errors = []; charts = []; start_time = time.monotonic()
    from dataset_v2 import find_track
    try:
        for index, path in enumerate(paths):
            control()
            try:
                track = find_track(path.parent)
                if not track:
                    raise ValueError('找不到音频文件')
                digest = hash_file(track)
                audio_path = cache/(digest+'.npy')
                if not audio_path.is_file():
                    raise ValueError('无匹配哈希的音频缓存；需要单独补采该曲，不会混用旧音频')
                audio = np.load(audio_path, mmap_mode='r', allow_pickle=False)
                if audio.ndim != 2 or audio.shape[1] != 80:
                    raise ValueError('音频特征维度不兼容')
                duration = len(audio)*HOP/SR
                # Inherit song split if available; unseen songs split by audio
                # hash, so duplicate encodings cannot leak between partitions.
                split = splits.get(digest, ('validation' if int(digest[:8],16)%10 == 0 else
                                           'test' if int(digest[:8],16)%10 == 1 else 'train'))
                text = read_text(path)
                for difficulty in discover_difficulties(text):
                    control()
                    try:
                        identity=(str(path.resolve()).casefold(),difficulty)
                        label = verified.get(identity)
                        if label is None:
                            raise ValueError('未通过标准/DX 与真实定数核对')
                        if chart_fingerprint(text, difficulty) != label['chart_sha256']:
                            raise ValueError('谱面内容在定数核对后已改变，请重新核对')
                        chart_type=label['chart_type']
                        cells = parse_chart(text, difficulty)
                        level = float(label['constant'])
                        designer = field(text, f'des_{difficulty}') or field(text, 'des')
                        if not 1 <= level <= 15.9:
                            raise ValueError('缺少有效定数/等级标签')
                        total = F(cells[-1]['end_beat'])
                        full = metrics(phrase_events(cells, 0, total), total)
                        db.execute('INSERT INTO charts VALUES(?,?,?,?,?,?)',
                                   (digest, chart_type,difficulty, level, split, json.dumps(full)))
                        charts.append(dict(song=digest,chart_type=chart_type,difficulty=difficulty, level=level, split=split, **full))
                        beats = [F(c['beat']) for c in cells]
                        # Track incoming physical lifetime; never discard a
                        # tail just because its head belongs to another phrase.
                        active_until = []; end = F(-1000)
                        for c in cells:
                            active_until.append(end)
                            end = max([end]+[F(c['start']) + object_tail(o,c['bpm'])*60/F(str(c['bpm'])) for o in c['objects']])
                        # Offset windows augment only the retrieval pool. The
                        # aligned training/validation rows and IDs stay intact.
                        layouts=[(8,0),(16,0)]
                        if split=='train':layouts.append((8,4))
                        seen_eight_beat_motifs=set()
                        for length, offset in layouts:
                            prefix='offset_' if offset else ''
                            for begin in range(offset, int(total), length):
                                finish = min(total, F(begin+length))
                                if finish-begin != length:
                                    counts[prefix+'partial_phrase'] += 1; continue
                                a = max(0, bisect_right(beats, F(begin))-1)
                                b = min(len(cells), bisect_right(beats, finish-F(1,10**9)))
                                c = cells[a]
                                left = float(F(c['start'])+(F(begin)-F(c['beat']))*60/F(str(c['bpm'])))
                                segment = cells[a:b]
                                if any(abs(item['bpm']-c['bpm'])>1e-6 for item in segment):
                                    counts[prefix+'tempo_boundary_phrase'] += 1; continue
                                right = left+length*60/c['bpm']
                                if left < 0 or right > duration+.05:
                                    counts[prefix+'outside_audio_phrase'] += 1; continue
                                events = phrase_events(cells[a:b], begin, finish)
                                if not events:
                                    counts[prefix+'silence_phrase'] += 1; continue
                                # Remove absolute timing from identity, keep the
                                # entire rhythm/geometry; not a single-note ID.
                                motif = fingerprint([(e['beat'],e['objects']) for e in events])
                                incoming=active_until[a]
                                if F(c['beat']) < begin:
                                    incoming=max([incoming]+[F(c['start'])+object_tail(o,c['bpm'])*60/F(str(c['bpm'])) for o in c['objects']])
                                clear = float(incoming) <= left+.001
                                if offset and not clear:
                                    counts['offset_occupied_entry']+=1;continue
                                if offset and motif in seen_eight_beat_motifs:
                                    counts['offset_repeated_motif']+=1;continue
                                y=np.asarray(metrics(events,length)['vector'],dtype=np.float32)
                                if not np.isfinite(y).all():
                                    raise ValueError('片段目标特征含 NaN/Inf')
                                if length==8 and clear:
                                    seen_eight_beat_motifs.add(motif)
                                if offset:
                                    db.execute('INSERT INTO offset_phrases(song,chart_type,difficulty,level,bpm,start,motif,events,y,designer,source_chart) VALUES(?,?,?,?,?,?,?,?,?,?,?)',
                                               (digest,chart_type,difficulty,level,c['bpm'],left,motif,
                                                json.dumps(events,ensure_ascii=False),y.tobytes(),
                                                designer,str(path.resolve())))
                                    counts['offset_phrases']+=1
                                    continue
                                x=audio_context(audio,left,right,duration,level,difficulty,c['bpm'],chart_type)
                                if not np.isfinite(x).all():
                                    raise ValueError('片段音频特征含 NaN/Inf')
                                db.execute('INSERT INTO phrases(song,split,chart_type,difficulty,level,bpm,beats,start,entry_clear,motif,events,x,y,designer,source_chart) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                           (digest,split,chart_type,difficulty,level,c['bpm'],length,left,int(clear),motif,
                                            json.dumps(events,ensure_ascii=False),x.tobytes(),y.tobytes(),
                                            designer,str(path.resolve())))
                                counts[split+'_phrases'] += 1
                        counts['charts'] += 1
                    except (ValueError, KeyError, IndexError, ZeroDivisionError) as exc:
                        errors.append(dict(chart=str(path), difficulty=difficulty, reason=str(exc)))
                counts['songs'] += 1
                del audio
            except (ValueError, OSError) as exc:
                errors.append(dict(chart=str(path),reason=str(exc)))
            if index%10 == 0 or index+1 == len(paths):
                db.commit()
                progress(stage='bank', batch=index+1, batches=len(paths), counts=dict(counts),
                         elapsed_seconds=time.monotonic()-start_time)
        db.commit()
        if counts['train_phrases'] == 0:
            raise ValueError('没有可用训练配置片段，请查看逐曲失败报告')
        # Empirical whole-chart envelopes, not universal minimum star quotas.
        bands_by_type={}
        for chart_type in ('standard','dx'):
          bands={}
          for level in np.arange(1,16,.5):
            rows = [c for c in charts if c['split']=='train' and c['chart_type']==chart_type and abs(c['level']-level)<=.75]
            if len(rows) >= 10:
                values = np.array([c['vector'] for c in rows])
                bands[f'{level:g}'] = dict(count=len(rows), q05=np.quantile(values,.05,axis=0).tolist(),
                                            q50=np.quantile(values,.5,axis=0).tolist(),q95=np.quantile(values,.95,axis=0).tolist(),
                                            ring_p99=float(np.quantile([c['longest_ring'] for c in rows],.99)))
          bands_by_type[chart_type]=bands
        manifest = dict(schema=SCHEMA, complete=True, source=str(source.resolve()), cache=str(cache.resolve()),
                        counts=dict(counts), fields=FIELDS, audio_features=246, exclusions=len(errors),
                        bank_schema=2,catalog_audit=str(catalog_path.resolve()),catalog_sha256=hash_file(catalog_path),
                        retrieval_window_offsets=[0,4],
                        bands_by_type=bands_by_type, limited_build=bool(limit), elapsed_seconds=time.monotonic()-start_time)
        atomic_json(output/'manifest.json', manifest)
        return manifest
    finally:
        db.close()
        atomic_json(output/'exclusions.json', errors)
