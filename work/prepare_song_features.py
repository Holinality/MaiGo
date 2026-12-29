"""Extract frozen dual-stream activations once per chart, never per window."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from collections import Counter

import numpy as np
import torch

from context_transformer_v4 import ContextChartTransformer060, MERTModelConfig
from mert_audio import validate_schema
from song_plan_data import songs
from song_features import song_features, bar_metadata, meter_audio


def load_base(path):
    from numpy.core.multiarray import _reconstruct
    allowed = [_reconstruct, np.dtype, np.ndarray, type(np.dtype('uint32'))]
    with torch.serialization.safe_globals(allowed):
        ck = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if ck.get('schema') != ContextChartTransformer060.architecture or ck.get('generation_only'):
        raise ValueError('Expected a trained MERT base checkpoint')
    from plan_context_policy import AUDIO_PLAN_CONTEXT
    if ck.get('plan_context_policy') != AUDIO_PLAN_CONTEXT:
        raise ValueError('Whole-song training requires audio-grounded planning')
    validate_schema(ck)
    return ck


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def build_batch(base, batch, device):
    def pad(key):
        return torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(row[key]) for row in batch], batch_first=True).to(device)
    valid = pad('plan_valid').bool()
    with torch.no_grad():
        hidden = song_features(base, pad('bar_audio'), pad('mert_bar_audio'),
                               pad('metadata'), pad('meter'), valid)
    if not torch.isfinite(hidden).all():
        raise ValueError('Non-finite encoder features')
    hidden = hidden.half().cpu()
    for i, r in enumerate(batch):
        size = len(r['plan_valid'])
        yield dict(split=r['split'], audio_sha256=r['audio_sha256'], plan_file=r['plan_file'],
                   level=r['level'], difficulty=r['difficulty'], x=hidden[i, :size].clone(),
                   roles=torch.from_numpy(r['section_roles']).long(),
                   valid=torch.from_numpy(r['plan_valid']).bool(),
                   plan=torch.from_numpy(r['plan_target']).float(),
                   rhythm=torch.from_numpy(r['rhythm_target']).float())


def _identity(cache, schema, audit, ck):
    catalog, index = digest(audit), digest(cache/'index.jsonl')
    if validate_schema(schema) != validate_schema(ck):
        raise ValueError('Feature cache and base MERT models differ')
    if schema.get('cache_kind') == 'maigo-song-cache-v1':
        if schema.get('catalog_sha256') != catalog or schema.get('index_sha256') != index:
            raise ValueError('Song cache catalog or index has changed')
    elif catalog != ck['catalog_sha256'] or schema.get('cache_kind'):
        raise ValueError('Base model and catalog snapshot differ')
    return catalog, index


def _prior_rows(prior, base, base_catalog):
    if prior is None:
        return [], None
    data = torch.load(prior, weights_only=True, mmap=True, map_location='cpu')
    if (data.get('schema') != 'maigo-song-features-v1' or data['base_sha256'] != base
            or data.get('base_catalog_sha256', data['catalog_sha256']) != base_catalog):
        raise ValueError('Prior features were extracted with a different base or catalog')
    return list(data['rows']), (data['catalog_sha256'], data['index_sha256'])


def _extend_identity(prior, current):
    if prior is None:
        return current
    return tuple(hashlib.sha256(('maigo-song-append-v1/'+old+'/'+new).encode()).hexdigest()
                 for old, new in zip(prior, current))


def _register(record, splits, files, previous):
    sha, split, file = record['audio_sha256'], record['split'], record['plan_file']
    if split not in ('train','validation','test') or splits.setdefault(sha, split) != split:
        raise ValueError('Audio split leakage: ' + sha)
    if file in files or (sha, record['difficulty']) in previous:
        raise ValueError('Duplicate chart in incremental input: ' + file)
    files.add(file)


def prepare(path, output, device, cache=None, audit=None, prior_features=None):
    ck = load_base(path)
    cache = Path(cache or ck['cache'])
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    schema = json.loads((cache/'schema.json').read_text(encoding='utf-8'))
    audit = Path(audit or (cache/'source-audit.json' if schema.get('cache_kind') else ck['catalog_audit']))
    current = _identity(cache, schema, audit, ck)
    base_digest = digest(path)
    rows, prior = _prior_rows(prior_features, base_digest, ck['catalog_sha256'])
    catalog, index = _extend_identity(prior, current)
    splits, files = {}, set()
    for row in rows:
        _register(row, splits, files, ())
    previous = {(r['audio_sha256'], r['difficulty']) for r in rows}
    original_count = len(rows)
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    from dataset_v2 import SR, HOP
    if (not schema.get('complete') or schema['bar_audio_schema'] != MULTISCALE_AUDIO_SCHEMA
            or schema.get('sample_rate') != SR or schema.get('hop_length') != HOP):
        raise ValueError('Full multiscale DX cache required')
    base = ContextChartTransformer060(MERTModelConfig(**ck['model_config']), ck['learning_profile'],
                                      ck['audio_padding_policy'], ck['plan_context_policy'])
    base.load_state_dict(ck['model'], strict=True)
    base.eval().requires_grad_(False).to(device)
    batch = []
    last, audio = None, None
    for record in songs(cache, audit):
        _register(record, splits, files, previous)
        sha = record['audio_sha256']
        if sha != last:
            if not re.fullmatch(r'[a-f0-9]{64}', sha):
                raise ValueError('Invalid feature name')
            audio = np.load(cache/(sha+'.npy'), allow_pickle=False)
            last = sha
        times = record['bar_times']
        record['metadata'] = bar_metadata(times, record['level'], record['difficulty'])
        record['meter'] = meter_audio(audio, times)
        if not record['plan_valid'].any():
            raise ValueError('No valid bars: '+record['plan_file'])
        batch.append(record)
        if len(batch) == 16:
            rows.extend(build_batch(base, batch, device))
            batch.clear()
            if len(rows) % 400 == 0:
                print('charts', len(rows), flush=True)
    if batch:
        rows.extend(build_batch(base, batch, device))
    if len(rows) == original_count:
        raise ValueError('No eligible new DX charts found')
    print('added',len(rows)-original_count,'reused',original_count,flush=True)
    print('charts by split', Counter(r['split'] for r in rows), 'songs',
          Counter(s for s,_ in {(r['split'],r['audio_sha256']) for r in rows}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Write exclusively, never truncate another run's features on failure.
    with output.open('xb') as f:
        try:
            torch.save(dict(schema='maigo-song-features-v1', base_sha256=base_digest,
                            base_catalog_sha256=ck['catalog_sha256'], catalog_sha256=catalog,
                            index_sha256=index, prior=prior, source=current, rows=rows), f)
        except BaseException:
            f.close()
            output.unlink(missing_ok=True)
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cache', type=Path)
    p.add_argument('--audit', type=Path)
    p.add_argument('--prior-features', type=Path, help='Append new charts only, from this same base')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    torch.set_num_threads(4)
    prepare(args.base, args.out, args.device, args.cache, args.audit, args.prior_features)
