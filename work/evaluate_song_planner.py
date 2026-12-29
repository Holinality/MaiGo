"""Paired DX MASTER validation of a frozen song planner against saved E12 predictions."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from musical_structure import PLAN_FIELDS
from song_transformer import OBJECTIVE, SCHEMA, SongTransformer
from train_song_planner import pack, split_rows


def paired_rows(data, manifest, split):
    """Fail on missing or substituted charts instead of evaluating an intersection."""
    if split not in ('validation', 'test'):
        raise ValueError('Only held-out DX charts may be compared')
    if (manifest['checkpoint_sha256'] != data['base_sha256'] or
            manifest['catalog_sha256'] != data['catalog_sha256'] or
            any(manifest[k] for k in ('guidance', 'prior', 'references', 'sustain'))):
        raise ValueError('Incompatible E12 base, catalog or inference conditions')
    rows = {r['plan_file']: r for r in split_rows(data)[split] if r['difficulty'] == 5}
    chosen = [r for r in manifest['entries'] if r['split'] == split]
    if (not rows or len(chosen) != len(rows) or {e['file'] for e in chosen} != rows.keys()
            or manifest['counts'][split] != len(rows)):
        raise ValueError('E12 and song-head DX MASTER lists do not match')
    for entry in chosen:
        name = entry['file']
        row = rows[name]
        if (Path(name).name != name or not name.endswith('.plan.npz') or
                entry['audio_sha256'] != row['audio_sha256'] or
                entry['bars'] != len(row['valid']) or entry['level'] != row['level']):
            raise ValueError('Unpaired chart identity: ' + name)
    return [rows[name] for name in sorted(rows)]


def legal_plan(plan):
    """Apply the same range guarantees as SongTransformer.predict to the control."""
    p = plan.clamp_min(0.)
    p[:, 1] = torch.maximum(p[:, 1], p[:, 0])
    p[:, 2:6] = p[:, 2:6].clamp_max(1.)
    p[:, 7:] = p[:, 7:].clamp_max(1.)
    return p


def errors(row, plan, logits):
    """One row per observation. Empty metrics remain unmeasured, not zero."""
    valid, roles = row['valid'], row['roles']
    target, rhythm = row['plan'], row['rhythm']
    n = len(valid)
    if (plan.shape != target.shape or logits.shape != rhythm.shape or
            plan.shape != (n, 12) or logits.shape != (n, 16) or roles.shape != (n,)
            or valid.dtype != torch.bool or not valid.any()):
        raise ValueError('Misaligned bar axes')
    if not all(torch.isfinite(v[valid]).all() for v in (plan, target, logits, rhythm)):
        raise ValueError('Non-finite values on real bars')
    heard = valid & (rhythm.sum(-1) > 0)
    if (rhythm[valid] < 0).any() or not torch.allclose(
            rhythm[heard].sum(-1), torch.ones_like(rhythm[heard, 0]), atol=1e-5):
        raise ValueError('Rhythm targets must be empty or normalized')
    ce = -(rhythm[heard].double() * logits[heard].double().log_softmax(-1)).sum(-1)
    residual = plan.double() - target.double()
    absolute = residual[valid].abs()
    same = valid[1:] & valid[:-1] & roles[1:].eq(roles[:-1])
    adjacent = (residual[1:] - residual[:-1])[same].abs().mean(-1)

    # Merge contiguous bars of one acoustic role. Missing bars interrupt both
    # runs and transition pairs, even if the next label happens to match.
    starts = (valid & ~torch.nn.functional.pad(same, (1, 0))).nonzero().flatten().tolist()
    stops = (valid & ~torch.nn.functional.pad(same, (0, 1))).nonzero().flatten().add(1).tolist()
    sections = torch.stack([residual[i:j].mean(0) for i, j in zip(starts, stops)])
    linked = torch.tensor([a == b for a, b in zip(stops, starts[1:])], dtype=torch.bool)
    change = (sections[1:] - sections[:-1])[linked].abs().mean(-1)
    return dict(plan_mae=absolute.mean(-1), rhythm_ce=ce, within_section_delta_mae=adjacent,
                section_mean_mae=sections.abs().mean(-1), section_delta_mae=change,
                **dict(zip(PLAN_FIELDS, absolute.unbind(-1))))


def summarize(songs, control):
    """Pool charts within audio SHA, then give each paired song one vote."""
    result = {}
    for name in next(iter(songs.values()))['song']:
        pairs = []
        for scores in songs.values():
            old = torch.cat(scores[control][name])
            new = torch.cat(scores['song'][name])
            if old.shape != new.shape:
                raise ValueError('Unmatched observations for ' + name)
            if old.numel():
                pairs.append((old.mean().item(), new.mean().item(), old.numel()))
        if not pairs:
            result[name] = dict(songs=0, observations=0)
            continue
        n = sum(size for _, _, size in pairs)
        before, after = (mean(p[i] for p in pairs) for i in (0, 1))
        ties = sum(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9) for a, b, _ in pairs)
        wins = sum(b < a and not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-9)
                   for a, b, _ in pairs)
        result[name] = dict(songs=len(pairs), observations=n, better=wins, tied=ties,
                            worse=len(pairs)-wins-ties, e12=before, song=after, delta=after-before,
                            pooled_e12=sum(a*size for a, _, size in pairs)/n,
                            pooled_song=sum(b*size for _, b, size in pairs)/n)
    return result


@torch.inference_mode()
def evaluate(features, head, baseline, split='validation'):
    data = torch.load(features, weights_only=True, map_location='cpu', mmap=True)
    state = torch.load(head, weights_only=True, map_location='cpu')
    keys = ('base_sha256', 'catalog_sha256', 'index_sha256')
    if (state['schema'] != SCHEMA or state['objective'] != OBJECTIVE or
            any(data[k] != state[k] for k in keys)):
        raise ValueError('Song head and feature identities do not match')
    manifest = json.loads((baseline/'manifest.json').read_text(encoding='utf8'))
    rows = paired_rows(data, manifest, split)
    model = SongTransformer(state['base_width'], state['width']).eval()
    model.load_state_dict(state['model'], strict=True)
    songs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for pos in range(0, len(rows), 8):
        chunk = rows[pos:pos+8]
        x, roles, valid, _, _ = pack(chunk, 'cpu')
        plans, logits = model.predict(x, roles, valid)
        for i, r in enumerate(chunk):
            n = len(r['valid'])
            with np.load(baseline/r['plan_file'], allow_pickle=False) as file:
                old, old_logits = (torch.from_numpy(file[k]) for k in ('plan', 'rhythm'))
            for key, plan, rhythm in (('song', plans[i, :n], logits[i, :n]), ('e12', old, old_logits),
                                      ('e12_legal', legal_plan(old), old_logits)):
                for name, values in errors(r, plan, rhythm).items():
                    songs[r['audio_sha256']][key][name].append(values)
    return dict(schema='maigo-song-evaluation-v1', split=split, difficulty=5,
                charts=len(rows), songs=len(songs), epoch=state['epoch'], updates=state['updates'],
                head_sha256=hashlib.sha256(head.read_bytes()).hexdigest(),
                identities={k: data[k] for k in keys}, fields=PLAN_FIELDS,
                pairs=[dict(file=r['plan_file'], audio_sha256=r['audio_sha256']) for r in rows],
                definitions=dict(aggregation='Equal per song. Pooled values weight each observation equally.',
                                 delta='Song predict minus E12. Negative means lower error.',
                                 rhythm_ce='Nats per valid bar with non-empty target, using 16 logits.',
                                 sections='Contiguous valid bars with the same acoustic role.',
                                 section_delta_mae='Error of the signed difference of neighboring section means.',
                                 control='Fixed clocks, no references, prior or guidance. E12 raw and range-matched.'),
                metrics=summarize(songs, 'e12'), range_matched=summarize(songs, 'e12_legal'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('features', 'head', 'baseline', 'out'):
        parser.add_argument('--' + key, required=True, type=Path)
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    args = parser.parse_args()
    torch.set_num_threads(4)
    report = evaluate(args.features, args.head, args.baseline, args.split)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf8')
    print(json.dumps({k: v for k, v in report['metrics'].items() if k not in PLAN_FIELDS}))
