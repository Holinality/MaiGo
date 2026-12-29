"""Save unedited dual-stream DX MASTER plan and rhythm predictions for paired evaluation.

Use the same --base, --cache and --audit as prepare_song_features.py. The
cache index must still resolve its original timing charts and structure files.
"""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import time

import numpy as np
import torch

from chart_schema_v2 import metadata_vector, read_text
from chart_schema_v3 import ALPHABET, parse_chart
from context_transformer_v4 import MERTModelConfig
from dataset_v2 import SR, HOP, global_audio_plan
from generate_context_v4 import InferenceTransformer060
from learning_profile_v4 import require_generation_training
from local_audio_plan_v4 import local_plan_windows, window_contributions
from mert_audio import validate_schema
from prepare_song_features import digest, load_base
from reference_context_v4 import chart_key_resolver


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def selection(cache, audit):
    resolve = chart_key_resolver()
    catalog = {(resolve(r['chart']), int(r['difficulty'])): r
               for r in read(audit)['charts'] if r['status'] in ('weak', 'verified')}
    splits = defaultdict(set)
    by_plan = {}
    with (cache/'index.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            r = json.loads(line)
            splits[r['audio_sha256'].strip().lower()].add(r['split'])
            if r['split'] not in ('test', 'validation') or int(r['difficulty']) != 5:
                continue
            item = catalog.get((resolve(r['chart']), 5))
            if item is None or item['chart_type'] != 'dx':
                continue
            record = {k: r[k] for k in ('audio_sha256', 'chart', 'plan_file', 'split',
                                          'structure_file', 'mert_global_file', 'audio_file')}
            record['level'] = float(item['constant'])
            key = r['plan_file']
            if (Path(key).name != key or not key.endswith('.plan.npz') or
                    by_plan.setdefault(key, record) != record):
                raise ValueError('Invalid or ambiguous plan: ' + key)
    if any(len(items) != 1 for items in splits.values()):
        raise ValueError('Audio hash shared across splits')
    if not by_plan:
        raise ValueError('No held-out DX MASTER charts found')
    return sorted(by_plan.values(), key=lambda r: (r['split'], r['plan_file']))


def load_model(ck, cache, audit, device):
    schema = read(cache/'schema.json')
    if (ck['alphabet'] != ALPHABET or not schema.get('complete') or
            validate_schema(ck) != validate_schema(schema)):
        raise ValueError('Base model and cache mismatch')
    if digest(audit) != ck['catalog_sha256']:
        raise ValueError('Base model and source audit mismatch')
    profile, policy = require_generation_training(ck)
    model = InferenceTransformer060(MERTModelConfig(**ck['model_config']), profile,
                                    ck['audio_padding_policy'], policy)
    model.load_state_dict(ck['model'], strict=True)
    model.configure('dx', [])  # Do not invoke references() or query any chart bank.
    return model.to(device).eval()


def tempo_clock(r):
    # Only the time and active BPM of the held-out chart are retained. No attack
    # mask, note identity, token, plan target or rhythm label enters inference.
    cells = parse_chart(read_text(Path(r['chart'])), 5)
    changes = [(float(Fraction(c['start'])), c['bpm']) for i, c in enumerate(cells)
               if i == 0 or c['bpm'] != cells[i-1]['bpm']]
    return tuple(zip(*changes))


@torch.inference_mode()
def predict(model, cache, r, device, amp):
    audio = np.load(cache/r['audio_file'], allow_pickle=False).astype(np.float32)
    duration = len(audio)*HOP/SR
    structure = read(r['structure_file'])
    if structure['audio_sha256'] != r['audio_sha256']:
        raise ValueError('Structure clock mismatch')
    with np.load(cache/r['plan_file'], allow_pickle=False) as data:
        intervals = data['bar_times'].tolist()
        bars = data['bar_audio']
        model.set_section_roles(data['section_roles'])
        model.mert_bar = data['mert_bar_audio']
    model.mert_global = np.load(cache/r['mert_global_file'], allow_pickle=False)
    windows = local_plan_windows(intervals, duration, seconds=12.)
    mix = window_contributions(intervals, windows, structure['segments'], margin=2.)
    starts, tempos = tempo_clock(r)
    count = len(bars)
    total = np.zeros(count, np.float64)
    plan = np.zeros((count, 12), np.float32)
    rhythm = np.zeros((count, 16), np.float32)
    common = dict(global_audio=torch.as_tensor(global_audio_plan(audio)[None], device=device),
                  bar_audio=torch.as_tensor(bars[None], device=device),
                  bar_lengths=torch.tensor([count], device=device))
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        heads = model.prepare_song_heads(count)
        for (start, end, _), group in zip(windows, mix, strict=True):
            bpm = tempos[max(0, bisect_right(starts, start)-1)]
            left = max(0, int((start-2)*SR/HOP))
            right = min(len(audio), int((end+2)*SR/HOP)+1)
            model.set_phrase_context(dict(start=str(start), bpm=bpm), [])
            if model.prior or model.reference or model.sustain_length:
                raise ValueError('Baseline requires empty prior, reference and sustain state')
            metadata = metadata_vector(dict(bpm=bpm, level=r['level'], difficulty=5), start/duration)
            p, h = model.predict_heads(
                heads, **common, audio=torch.as_tensor(audio[None, left:right], device=device),
                audio_lengths=torch.tensor([right-left], device=device),
                metadata=torch.tensor([metadata], device=device))
            inds = [i for i, _ in group]
            weights = np.array([w for _, w in group], np.float32)
            total[inds] += weights
            plan[inds] += weights[:, None] * p[0, inds].float().cpu().numpy()
            rhythm[inds] += weights[:, None] * h[0, inds].float().cpu().numpy()
    if not (np.allclose(total, 1.) and np.isfinite(plan).all() and np.isfinite(rhythm).all()):
        raise ValueError('Non-finite or uncovered bars')
    return plan, rhythm, len(windows)


def build(base, out, cache=None, audit=None):
    started = time.monotonic()
    ck = load_base(base)
    cache = Path(cache or ck['cache']).resolve()
    audit = Path(audit or ck['catalog_audit']).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists() or any(out.glob('*.plan.npz')):
        raise FileExistsError('Choose a fresh output directory to avoid replacing cached plans')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if device.type == 'cuda':
        fraction = min(1., 1800*2**20 / torch.cuda.get_device_properties(device).total_memory)
        torch.cuda.set_per_process_memory_fraction(fraction, device)
    model = load_model(ck, cache, audit, device)
    records = selection(cache, audit)
    counts = dict(Counter(r['split'] for r in records))
    print(counts, flush=True)
    report = dict(checkpoint=str(base.resolve()), checkpoint_sha256=digest(base), updates=ck['updates'],
                  catalog_sha256=ck['catalog_sha256'], cache=str(cache), index_sha256=digest(cache/'index.jsonl'),
                  counts=counts, split_audio_overlap=0, model_context=ck['plan_context_policy'],
                  mode='DX 5, fixed cached bars and source tempo map, native + MERT, '
                       + ('BF16 autocast' if amp else 'FP32'),
                  window_seconds=12, margin_seconds=2, blend='window_contributions',
                  references=False, prior=False, sustain=False, guidance=False,
                  arrays={'plan': 'float32 [bars,12]', 'rhythm': 'float32 [bars,16] logits'},
                  entries=[])
    del ck
    for i, r in enumerate(records, 1):
        plan, rhythm, windows = predict(model, cache, r, device, amp)
        filename = r['plan_file']
        with (out/filename).open('xb') as stream:
            np.savez(stream, plan=plan, rhythm=rhythm)
        report['entries'].append(dict(file=filename, split=r['split'], audio_sha256=r['audio_sha256'],
                                      bars=len(plan), windows=windows, level=r['level']))
        if i == 1 or i % 20 == 0 or i == len(records):
            print(i, len(records), round(time.monotonic()-started, 2), 'seconds', flush=True)
    if device.type == 'cuda':
        report['peak_reserved_MiB'] = torch.cuda.max_memory_reserved(device)/2**20
    report['elapsed_seconds'] = time.monotonic()-started
    (out/'manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path, help='Original MERT training checkpoint')
    parser.add_argument('--out', required=True, type=Path, help='New baseline directory')
    parser.add_argument('--cache', type=Path, help='Override the cache path stored in the checkpoint')
    parser.add_argument('--audit', type=Path, help='Override the path to the matching source audit')
    args = parser.parse_args()
    torch.set_num_threads(2)
    build(args.base, args.out, args.cache, args.audit)
