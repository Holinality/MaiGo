"""Compare neural first differences at old computation boundaries, before retrieval."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate_song_planner import paired_rows, legal_plan
from train_song_planner import pack
from song_transformer import SongTransformer


@torch.inference_mode()
def measure(features, head, baseline, cache):
    data = torch.load(features,weights_only=True,map_location='cpu',mmap=True)
    model = torch.load(head,weights_only=True,map_location='cpu')
    if any(model[k]!=data[k] for k in ('base_sha256','catalog_sha256','index_sha256')):
        raise ValueError('Incorrect base or dataset')
    net = SongTransformer(model['base_width'],model['width'])
    net.load_state_dict(model['model'])
    net.eval()
    manifest = json.loads((baseline/'manifest.json').read_bytes())
    rows = paired_rows(data,manifest,'test')
    samples = {}
    for r in rows:
        x,roles,valid,y,_ = pack([r],'cpu')
        p = net.predict(x,roles,valid)[0][0]
        with np.load(cache/r['plan_file'],allow_pickle=False) as f:
            seconds = f['bar_times'].mean(axis=1)
        with np.load(baseline/r['plan_file'],allow_pickle=False) as f:
            old = legal_plan(torch.tensor(f['plan']))
        inside = (valid[0,1:] & valid[0,:-1]) & (roles[0,1:]==roles[0,:-1])
        old_window = torch.tensor(np.diff(np.floor(seconds/12.)) != 0)
        old_group = torch.arange(1,len(seconds)) % 8 == 0
        for key, mask in [('12s',old_window),('8bars',old_group),
                          ('interior',~(old_window|old_group))]:
            selected = inside & mask
            if not selected.any():
                continue
            truth,a,b = [z.diff(dim=0)[selected] for z in (y[0],old,p)]
            samples.setdefault(key,[]).append([int(selected.sum()),(a-truth).abs().mean().item(),
                                               (b-truth).abs().mean().item(),
                                               *[v.abs().mean().item() for v in (truth,a,b)]])
    report={}
    for name,values in samples.items():
        arr=np.array(values)
        report[name]=dict(songs=len(arr),cuts=int(arr[:,0].sum()),
                          improved=int((arr[:,1]>arr[:,2]).sum()),
                          **dict(zip(('e12_error','new_error','human_change','e12_change','new_change'),
                                     arr.mean(axis=0)[1:].tolist())))
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('features','head','baseline','cache','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(4)
    report=measure(args.features,args.head,args.baseline,args.cache)
    print(report)
    args.out.write_text(json.dumps(report,indent=2),encoding='utf8')
