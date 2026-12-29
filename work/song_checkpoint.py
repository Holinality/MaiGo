"""Package a validated whole-song head with the exact frozen base it used."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from song_transformer import SongTransformer, SCHEMA, OBJECTIVE


def load_song_head(ck, chart_type, difficulty):
    marked = any(k in ck for k in ('song_planner_schema','song_planner'))
    if not marked:
        return None
    if (not ck.get('generation_only') or ck.get('song_planner_schema') != SCHEMA
            or not isinstance(ck.get('song_planner'),dict)):
        raise ValueError('全曲规划权重标识不完整或版本不匹配')
    if chart_type!='dx' or difficulty not in (2,3,4,5,6):
        raise ValueError('该全曲模型仅训练了 DX 难度槽 2 至 6')
    head = ck['song_planner']
    if (head.get('schema')!=SCHEMA or head.get('objective')!=OBJECTIVE
            or head.get('base_width')!=ck['model_config']['d_model']
            or head.get('width')!=128 or head.get('epoch',0)<1 or head.get('updates',0)<1
            or head.get('base_sha256')!=ck.get('song_base_sha256')
            or not math.isfinite(head.get('validation',{}).get('total',float('nan')))):
        raise ValueError('全曲规划模型与底座或验证信息不匹配')
    net = SongTransformer(head['base_width'],head['width'])
    net.load_state_dict(head['model'],strict=True)
    if (not all(torch.isfinite(v).all() for v in net.state_dict().values())
            or (net.std<=0).any() or (net.scale<=0).any()):
        raise ValueError('全曲规划模型数值错误')
    return net.requires_grad_(False).eval()


def package(base, head_path, target, name='AnonSong', revision='v1'):
    from prepare_song_features import digest, load_base
    from checkpoint_store import hand_reach_validation
    from mert_audio import validate_schema
    head = torch.load(head_path,map_location='cpu',weights_only=True)
    if digest(base)!=head['base_sha256']:
        raise ValueError('Training features belong to a different base')
    src = load_base(base)
    if src['catalog_sha256']!=head.get('base_catalog_sha256',head['catalog_sha256']):
        raise ValueError('Training catalogs do not match')
    base_info = json.loads(base.with_suffix('.json').read_text(encoding='utf8'))
    if (not base_info.get('complete') or base_info.get('file')!=base.name
            or base_info.get('size')!=base.stat().st_size
            or base_info.get('updates')!=src['updates']):
        raise ValueError('Base checkpoint sidecar mismatch')
    # Preserve the frozen hand decoder and its validation evidence. Never
    # transfer a publication permit, training cursor, optimizer or RNG state.
    keys=('schema','alphabet','model_config','model_version','updates','next_epoch','next_batch',
          'learning_profile','audio_padding_policy','plan_context_policy','objective_version',
          'plan_context_updates','enhanced_updates','sustain_active_windows','geometry_policy',
          'reference_policy','causal_prefix_policy')
    ck={k:src[k] for k in keys if k in src}
    ck.update(validate_schema(src))
    ck.update(generation_only=True,model_name=name,model_family='AnonSong',model_revision=revision,
              song_planner_schema=SCHEMA,song_base_sha256=head['base_sha256'],
              song_epoch=head['epoch'],song_updates=head['updates'],
              frozen_decoder_hand_validation=hand_reach_validation(base,src))
    if target.suffix!='.pt' or not target.name.startswith('checkpoint-'):
        raise ValueError('Use a checkpoint-*.pt filename')
    side=target.with_suffix('.json')
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() or side.exists():
        raise FileExistsError(target)
    bundle=dict(ck,model=src['model'],song_planner=head)
    load_song_head(bundle,'dx',5)
    tmp=target.with_suffix('.pt.part')
    with tmp.open('xb') as f:
        torch.save(bundle,f)
    replay=torch.load(tmp,weights_only=True,map_location='cpu',mmap=True)
    load_song_head(replay,'dx',5)
    del replay
    os.replace(tmp,target)
    info={k:v for k,v in ck.items() if k!='alphabet'}
    info.update(complete=True,managed=False,file=target.name,size=target.stat().st_size,
                saved_at=time.time(),sha256=digest(target),song_validation=head['validation'])
    draft=side.with_suffix('.json.part')
    draft.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    os.replace(draft,side)
    return info


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('base','head','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--revision',default='v1')
    a=p.parse_args()
    torch.set_num_threads(4)
    info=package(a.base,a.head,a.out,revision=a.revision)
    print(a.out,info['size'],info['sha256'])
