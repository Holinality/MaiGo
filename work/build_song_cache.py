"""Create a new offline DX whole-song cache without event windows or histories."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re

import numpy as np

from chart_schema_v2 import field, read_text
from chart_schema_v3 import SCHEMA, ExcludedSyntax, parse_chart
import mert_audio as mert
from musical_structure import MULTISCALE_AUDIO_SCHEMA, summarize
from section_labels_v043 import normalize
import structure_analyzer_v041 as structure

ROOT = Path(__file__).resolve().parents[1]
KIND = 'maigo-song-cache-v1'
FEATURE = '64 mel + 12 chroma + onset/rms/centroid/zcr'
MERT = dict(mert_audio_schema=mert.SCHEMA, mert_model=mert.MODEL_ID, mert_revision=mert.MODEL_REVISION,
            mert_features=mert.HIDDEN_SIZE, mert_rate=int(mert.FEATURE_RATE),
            mert_bar_alignment=mert.MERT_BAR_ALIGNMENT)


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _write(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def _prior(cache, contract):
    if cache is None:
        return {}
    schema = json.loads((cache / 'schema.json').read_bytes())
    if (not schema.get('complete') or mert.validate_schema(schema) != MERT
            or any(schema.get(k) != v for k, v in contract.items())):
        raise ValueError('旧缓存未完成，或原生音频、小节、段落、MERT 契约不一致')
    index = cache / 'index.jsonl'
    if schema.get('index_sha256') and schema['index_sha256'] != _sha(index):
        raise ValueError('旧缓存索引已改变')
    splits = {}
    with index.open(encoding='utf-8-sig') as stream:
        for line in stream:
            row = json.loads(line)
            sha, split = row['audio_sha256'], row['split']
            if not re.fullmatch('[a-f0-9]{64}', sha) or split not in ('train', 'validation', 'test'):
                raise ValueError('旧缓存摘要或分组无效')
            if splits.setdefault(sha, split) != split:
                raise ValueError(f'旧缓存音频跨分组：{sha}')
    return splits


def _track(folder):
    files = [p for p in folder.iterdir() if p.is_file()
             and p.suffix.lower() in ('.mp3', '.wav', '.flac', '.m4a', '.ogg')]
    exact = [p for p in files if p.stem.lower() == 'track']
    candidates = exact or files
    if len(candidates) != 1:
        raise ValueError(f'音频缺失或有歧义：{folder}')
    return candidates[0]


def _matrix(values, width, name):
    if (values.ndim != 2 or not len(values) or values.shape[1] != width
            or values.dtype.kind != 'f' or not np.isfinite(values).all()):
        raise ValueError(f'{name} 特征无效')
    return values


def _sections(track, sha, roots, device, duration):
    for root in roots:
        path = root / 'output-mct-v4/structure-cache' / (sha + '.structure.json')
        if path.is_file():
            info = json.loads(path.read_bytes())
            break
    else:
        # Use the project's pinned local Demucs weights even on first use.
        from structure_runtime import prepare_structure_runtime
        prepare_structure_runtime()
        if 'htdemucs' not in structure._DEMUCS_CACHE:
            structure._DEMUCS_CACHE['htdemucs'] = structure._offline_demucs().eval().cpu()
        info = structure.analyze(track, ROOT / 'output-mct-v4/structure-cache',
                                 device=device, capture_stems=True)
    if (info.get('analyzer') != structure.ANALYZER or info.get('model') != structure.MODEL
            or info.get('audio_sha256') != sha):
        raise ValueError(f'结构缓存与音频或分析器不匹配：{track}')
    return normalize(info['segments'], duration)


def _semantic(track, sha, previous, roots, device, extractors):
    if previous is not None:
        path = previous / (sha + '.mert.npy')
        if path.is_file():
            return np.load(path, allow_pickle=False, mmap_mode='r')
    # The encoder cache key includes the pinned model revision and schema.
    name = mert._feature_path(sha).name
    for root in roots:
        features = mert._load_cached_features(root / '.runtime/mert/features' / name)
        if features is not None:
            return features[0]
    if not extractors:
        extractors.append(mert.MERTExtractor(device))
    return extractors[0].extract_file(track)[0]


def _group(audit, splits):
    charts = defaultdict(list)
    for row in audit['charts']:
        if (row.get('chart_type') == 'dx' and row['status'] in ('verified', 'weak')
                and row['difficulty'] >= 2):
            charts[Path(row['chart']).resolve()].append(row)
    groups = defaultdict(list)
    for chart, labels in charts.items():
        if '宴' in chart.parent.name or field(read_text(chart), 'catcode') == '宴':
            continue
        track = _track(chart.parent)
        sha = _sha(track)
        bucket = int(sha[:8], 16) % 10
        split = splits.get(sha, {0: 'validation', 1: 'test'}.get(bucket, 'train'))
        if split == 'train':
            labels = [r for r in labels if r.get('quality_weight', 1) > 0]
        if labels:
            groups[(sha, split)].append((chart, track, labels))
    if not groups:
        raise ValueError('没有通过审核的 DX 谱面，请核对 [DX] 标签和等级')
    return groups


def build(source, cache, *, prior_cache=None, catalog=None, device='auto', local_levels=False):
    """Build only into a fresh directory. The final schema is the commit marker."""
    source, cache = Path(source).resolve(), Path(cache).resolve()
    if cache.exists():
        raise FileExistsError(cache)
    if not source.is_dir():
        raise NotADirectoryError(source)
    prior = Path(prior_cache).resolve() if prior_cache else None
    roots = [ROOT]
    if prior is not None and prior.parent.name == 'cache-syntax-v3':
        roots.insert(0, prior.parent.parent)
    if local_levels and catalog is not None:
        raise ValueError('Choose --catalog or --local-levels, not both')
    if catalog is None and not local_levels:
        catalogs = [p.parent for root in roots for p in (root/'output-mct-v4').glob('catalog-*/snapshot.json')]
        if not catalogs:
            raise ValueError('请用 --catalog 指向包含 snapshot.json 的本地定数目录')
        catalog = max(catalogs, key=lambda p: (p/'snapshot.json').stat().st_mtime)
    from mct_v4_dashboard import audit_training_source
    from dataset_v2 import SR, HOP, extract_audio
    from torch import cuda
    if device == 'auto':
        device = 'cuda' if cuda.is_available() else 'cpu'
    contract = dict(schema=SCHEMA, feature=FEATURE, sample_rate=SR, hop_length=HOP,
                    bar_audio_schema=MULTISCALE_AUDIO_SCHEMA, semantic_structure=structure.ANALYZER)
    splits = _prior(prior, contract)
    audit = audit_training_source(source, catalog, local_levels=local_levels)
    annotations = audit.get('section_annotations', {})
    groups = _group(audit, splits)
    cache.mkdir(parents=True, exist_ok=False)
    meta = dict(cache_kind=KIND, complete=False, source=str(source), **contract, **MERT)
    _write(cache/'schema.json', meta)
    _write(cache/'source-audit.json', audit)
    counts, extractors, excluded = Counter(), [], []
    indexed = set()
    try:
        with (cache/'index.jsonl').open('x', encoding='utf-8') as index:
            for number, ((sha, split), entries) in enumerate(groups.items(), 1):
                previous = prior if sha in splits else None
                track = entries[0][1]
                name = sha + '.npy'
                if previous is not None and (previous/name).is_file():
                    audio = np.load(previous/name, allow_pickle=False)
                else:
                    audio = extract_audio(track)
                _matrix(audio, 80, track)
                duration = len(audio) * HOP / SR
                local = _semantic(track, sha, previous, roots, device, extractors)
                _matrix(local, mert.HIDDEN_SIZE, 'MERT')
                if abs(len(local) / mert.FEATURE_RATE - duration) > .15:
                    raise ValueError(f'MERT 与原生音频时长不符：{track}')
                np.save(cache/name, audio.astype(np.float16, copy=False), allow_pickle=False)
                automatic = None
                for chart, _, labels in entries:
                    manual = annotations.get(str(chart).casefold())
                    if not manual and automatic is None:
                        automatic = _sections(track, sha, roots, device, duration)
                    sections = normalize(manual['segments'], duration) if manual else automatic
                    text = read_text(chart)
                    for label in labels:
                        diff = label['difficulty']
                        try:
                            cells = parse_chart(text, diff)
                        except ExcludedSyntax as exc:
                            excluded.append(dict(chart=str(chart), difficulty=diff, reason=str(exc)))
                            continue
                        if not cells:
                            raise ValueError(f'空谱面：{chart} #{diff}')
                        plan = summarize(cells, audio, SR, HOP, sections, multiscale=True)
                        if not plan['plan_valid'].any():
                            raise ValueError(f'没有落在音频中的有效小节：{chart} #{diff}')
                        plan['mert_bar_audio'] = mert.pool_bars(local, plan['bar_times'])
                        key = hashlib.sha256((str(chart) + str(diff) + text).encode('utf-8')).hexdigest()
                        filename = key + '.plan.npz'
                        with (cache/filename).open('xb') as output:
                            np.savez_compressed(output, **plan)
                        record = dict(chart=str(chart), difficulty=diff, plan_file=filename, split=split,
                                      manual_structure=bool(manual), audio_sha256=sha, audio_file=name,
                                      audio_frames=len(audio))
                        index.write(json.dumps(record, ensure_ascii=False) + '\n')
                        counts[split] += 1
                        indexed.add(sha)
                print(f'audio {number}/{len(groups)} plans {sum(counts.values())}', flush=True)
    finally:
        for extractor in extractors:
            extractor.close()
    if excluded:
        _write(cache/'excluded.json', excluded)
    if not counts:
        raise ValueError('筛选后没有可用的 DX 谱面')
    meta.update(complete=True, songs=len(indexed), plans=sum(counts.values()), splits=dict(counts),
                excluded=len(excluded),
                catalog_sha256=_sha(cache/'source-audit.json'), index_sha256=_sha(cache/'index.jsonl'))
    _write(cache/'schema.json', meta)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--cache', required=True, type=Path)
    parser.add_argument('--prior-cache', type=Path)
    labels = parser.add_mutually_exclusive_group()
    labels.add_argument('--catalog', type=Path)
    labels.add_argument('--local-levels', action='store_true', help='Use approximate local chart levels only')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      TORCH_HOME=str(ROOT/'.runtime/torch'), HF_HOME=str(ROOT/'.runtime/huggingface'))
    print(json.dumps(build(**vars(args)), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
