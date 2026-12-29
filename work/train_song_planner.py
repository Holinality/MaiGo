"""Train only the whole-song planning branch. No writes to the main job."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from fast_song_batches import FIELDS, PackedSongs, place_splits
from song_transformer import SongTransformer, SCHEMA, OBJECTIVE, song_loss


def pack(rows, device):
    return tuple(pad_sequence([r[key] for r in rows], batch_first=True).to(device)
                 for key in FIELDS)


def batches(data, size, rng=None):
    # Shuffle before bucketing. Do not let multiple difficulties from the
    # same song dominate a batch merely because they have the same length.
    order = list(data)
    if rng:
        rng.shuffle(order)
    pieces = []
    for start in range(0, len(order), size*10):
        subset = sorted(order[start:start+size*10], key=lambda r: len(r['valid']))
        pieces.extend(subset[i:i+size] for i in range(0,len(subset),size))
    if rng:
        rng.shuffle(pieces)
    return pieces


def stats(rows, key):
    total = square = count = 0
    for batch in batches(rows, 32):
        x = torch.cat([r[key][r['valid']] for r in batch]).double()
        total = total + x.sum(0)
        square = square + (x*x).sum(0)
        count += len(x)
    mean = total/count
    return mean.float(), (square/count-mean.square()).clamp_min(0.).sqrt().float()


def split_rows(data):
    if data.get('schema') != 'maigo-song-features-v1':
        raise ValueError('Unexpected feature schema')
    seen, charts = {}, set()
    grouped = dict(train=[],validation=[],test=[])
    for row in data['rows']:
        split, sha, file = row['split'], row['audio_sha256'], row['plan_file']
        if split not in grouped or not isinstance(sha,str) or not sha.strip():
            raise ValueError('Missing audio identity or invalid split')
        sha = sha.strip().lower()
        if file in charts or seen.setdefault(sha,split) != split:
            raise ValueError('Duplicate chart or audio split leakage')
        if not row['valid'].any():
            raise ValueError('Chart contains no valid music')
        charts.add(file)
        grouped[split].append(row)
    if not grouped['train'] or not grouped['validation']:
        raise ValueError('Both training and validation songs are required')
    return grouped


def train(args):
    start = time.monotonic()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    data = torch.load(args.features, map_location='cpu', weights_only=True, mmap=True)
    splits = split_rows(data)
    train, valid = splits['train'], splits['validation']
    engine = getattr(args, 'engine', 'fast')
    if engine not in ('fast', 'classic'):
        raise ValueError('Unknown batch engine')
    net = SongTransformer((train[0]['x'].size(-1)-164)//2)
    packed = (PackedSongs(train), PackedSongs(valid)) if engine == 'fast' else None
    def training_stats(key):
        return packed[0].stats(key) if packed else stats(train,key)
    mean, std = training_stats('x')
    net.mean.copy_(mean)
    net.std.copy_(std.clamp_min(.005))
    mean, std = training_stats('plan')
    net.center.copy_(mean)
    net.scale.copy_(std.clamp_min(.045))
    info = dict(schema=SCHEMA, objective=OBJECTIVE, width=net.width, base_width=net.base_width,
                base_sha256=data['base_sha256'], catalog_sha256=data['catalog_sha256'],
                base_catalog_sha256=data.get('base_catalog_sha256', data['catalog_sha256']),
                index_sha256=data['index_sha256'], seed=args.seed, batch_size=args.batch_size,
                learning_rate=args.lr, max_epochs=args.epochs, patience=args.patience,
                parameters=sum(p.numel() for p in net.parameters()),
                splits={s:dict(songs=len({r['audio_sha256'] for r in rows}),charts=len(rows),
                               bars=sum(int(r['valid'].sum()) for r in rows)) for s,rows in splits.items()})
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        print('CUDA unavailable, using CPU', flush=True)
        device = torch.device('cpu')
    try:
        net.to(device)
    except torch.cuda.OutOfMemoryError:
        print('Insufficient VRAM for song planner, using CPU', flush=True)
        device = torch.device('cpu')
        net.to(device)
    amp = device.type=='cuda' and torch.cuda.is_bf16_supported()
    if device.type=='cuda':
        torch.set_float32_matmul_precision('high')
    if packed:
        storage = place_splits(packed, device, args.batch_size)
    else:
        storage = 'rows'
        for row in train+valid:
            for key in FIELDS:
                row[key] = row[key].to(device)
    info.update(engine=engine, storage=storage, device=str(device),
                preparation_seconds=round(time.monotonic()-start, 3))
    (out/'config.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps(info),flush=True)
    opt = torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.02)
    steps = math.ceil(len(train)/args.batch_size)
    warmup, end = max(1,steps//2), steps*args.epochs
    def lr_scale(t):
        if t < warmup:
            return (t+1)/warmup
        return .1+.45*(1.+math.cos(math.pi*(t-warmup)/max(1,end-warmup)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)

    def run(rows, training):
        net.train(training)
        log = torch.zeros(6, device=device)
        shuffle = rng if training else None
        if packed:
            chunks = packed[0 if training else 1].batches(args.batch_size, device, shuffle)
        else:
            chunks = (pack(chunk,device) for chunk in batches(rows,args.batch_size,shuffle))
        for x,roles,mask,plan,rhythm in chunks:
            if training:
                opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=amp):
                    outputs = net(x,roles,mask)
                loss, terms = song_loss(net,outputs,plan,rhythm,roles,mask)
                if training:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                    scheduler.step()
            log.add_(terms,alpha=len(x))
        result = (log/len(rows)).tolist()
        if not all(math.isfinite(x) for x in result):
            raise ValueError('Non-finite training statistics')
        return dict(zip(('total','local','section','change','rhythm','recall'),result))

    best, chosen = float('inf'), 0
    for epoch in range(1,args.epochs+1):
        fit, val = run(train,True), run(valid,False)
        improved = val['total'] < best
        if improved:
            best, chosen = val['total'], epoch
            state = dict(**info, epoch=epoch, updates=epoch*steps, validation=val,
                         model={k:v.detach().cpu() for k,v in net.state_dict().items()})
            torch.save(state,out/'best.tmp')
            (out/'best.tmp').replace(out/'best.pt')
        row = dict(epoch=epoch, train=fit, validation=val,best=chosen,seconds=round(time.monotonic()-start,2))
        with (out/'history.jsonl').open('a',encoding='utf8') as stream:
            print(json.dumps(row),file=stream)
        print(json.dumps(row),flush=True)
        if epoch-chosen>=args.patience:
            break
    print('selected',chosen,'of',epoch,'validation',best,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--features',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--engine', choices=('fast','classic'), default='fast',
                   help='Gather packed song batches or use the original row-wise loader')
    p.add_argument('--epochs',type=int,default=18)
    p.add_argument('--patience',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=5.e-4)
    p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args()
    if min(args.epochs,args.patience,args.batch_size)<1 or not 0<args.lr<1:
        p.error('Require positive epochs, patience, batch size and learning rate')
    train(args)
