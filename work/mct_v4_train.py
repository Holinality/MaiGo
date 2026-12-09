"""Train independent 0.4 weights, with song-heldout and wrong-audio evaluation."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as fn
from mct_v4_core import SCHEMA, FIELDS, atomic_json, risk_features, render_chart
from mct_v4_model import PhrasePlanner
from mct_v4_risks import POLICY, variants, validation_gate


def prepare_risks(bank, folder, samples, progress, control):
    db = sqlite3.connect(str(Path(bank)/'phrases.sqlite'))
    # Separate versioned table: old occupation-only labels remain recoverable,
    # but cannot silently satisfy the new sampling policy.
    db.execute('CREATE TABLE IF NOT EXISTS risk_probes (policy TEXT, phrase_id INTEGER, split TEXT, kind TEXT, features BLOB, label REAL, report TEXT, PRIMARY KEY(policy,phrase_id,kind))')
    rows=[]
    for split,count in [('train',samples),('validation',max(16,samples//4))]:
        rows.extend(db.execute("SELECT id,split,events,beats,bpm,level,difficulty FROM phrases WHERE split=? AND beats=8 ORDER BY (id*1103515245+12345)%2147483647 LIMIT ?",(split,count)).fetchall())
    existing=set(db.execute('SELECT phrase_id,kind FROM risk_probes WHERE policy=?',(POLICY,)).fetchall())
    root = Path(folder)/('muri-training-labels-'+str(time.time_ns())); root.mkdir()
    jobs=[]; features=[]
    for index,(phrase_id,split,raw,beats,bpm,level,difficulty) in enumerate(rows):
        events=json.loads(raw)
        for kind,ev in variants(events,bpm):
            if (phrase_id,kind) in existing: continue
            file=root/f'{index:04d}-{kind}.txt'
            file.write_text(render_chart(ev,bpm,0,difficulty,level,end_beat=beats),encoding='utf-8')
            jobs.append(dict(file=str(file),difficulty=difficulty,kind=kind,phrase_id=phrase_id,split=split))
            features.append(risk_features(ev,beats))
    if not jobs:
        db.close(); return
    atomic_json(root/'jobs.json',jobs)
    cfg=json.loads(Path(__file__).with_name('muri-checker.json').read_text(encoding='utf-8'))
    command=[cfg['python'],'-X','utf8',str(Path(__file__).with_name('mct_v4_audit_batch.py')),
             '--jobs',str(root/'jobs.json'),'--engine',cfg['engine'],'--output',str(root/'labels.jsonl')]
    with (root/'console.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                                 creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while process.poll() is None:
                control()
                try: done=len((root/'labels.jsonl').read_text(encoding='utf-8').splitlines())
                except OSError: done=0
                progress(stage='muri_labels',batch=done,batches=len(jobs))
                time.sleep(.5)
            if process.returncode:
                raise RuntimeError('无理标签检查器失败：'+(root/'console.log').read_text(encoding='utf-8')[-1500:])
        finally:
            if process.poll() is None:
                process.terminate(); process.wait(timeout=10)
    labels=[json.loads(line) for line in (root/'labels.jsonl').read_text(encoding='utf-8').splitlines()]
    for row in labels:
        index=row['index']
        if row.get('parse_errors'):
            continue  # Syntax failure is NOT a physical unplayability label.
        job=jobs[index]
        db.execute('INSERT OR REPLACE INTO risk_probes(policy,phrase_id,split,kind,features,label,report) VALUES(?,?,?,?,?,?,?)',
                   (POLICY,job['phrase_id'],job['split'],job['kind'],np.asarray(features[index],np.float32).tobytes(),float(not row['passed']),json.dumps(row,ensure_ascii=False)))
    db.commit(); db.close()


def _load_phrase_splits(db):
    leakage = db.execute(
        'SELECT song FROM phrases GROUP BY song HAVING COUNT(DISTINCT split)>1 LIMIT 1'
    ).fetchone()
    if leakage is not None:
        raise ValueError(f'配置库同一歌曲跨训练/验证/测试集合：{leakage[0]}')

    def load(split):
        rows = db.execute(
            'SELECT x,y,level,song FROM phrases WHERE split=? AND beats=8 ORDER BY id', (split,)
        ).fetchall()
        if not rows:
            raise ValueError(f'缺少 {split} 样本；不能用训练集伪装验证集')
        features = np.stack([np.frombuffer(row[0], np.float32) for row in rows])
        targets = np.stack([np.frombuffer(row[1], np.float32) for row in rows])
        levels = np.asarray([row[2] for row in rows], dtype=np.float64)
        if (features.shape[1] != 246 or targets.shape[1] != len(FIELDS)
                or not all(np.isfinite(value).all() for value in (features, targets, levels))):
            raise ValueError(f'{split} 的片段特征维度错误或存在 NaN/Inf')
        return features, targets, levels, [row[3] for row in rows]

    return load('train'), load('validation')


def _load_risk_splits(db):
    invalid = db.execute(
        'SELECT r.phrase_id FROM risk_probes r LEFT JOIN phrases p ON r.phrase_id=p.id '
        'WHERE r.policy=? AND (p.id IS NULL OR p.split!=r.split OR r.split IS NULL) LIMIT 1',
        (POLICY,),
    ).fetchone()
    if invalid is not None:
        raise ValueError(f'风险标签与原谱段的分组不一致：{invalid[0]}')
    splits = []
    for split in ('train', 'validation'):
        rows = db.execute(
            'SELECT features,label,kind FROM risk_probes WHERE policy=? AND split=? '
            'ORDER BY phrase_id,kind', (POLICY, split),
        ).fetchall()
        if not rows:
            raise ValueError(f'缺少按歌曲隔离的风险标签：{split}')
        features = np.stack([np.frombuffer(row[0], np.float32) for row in rows])
        labels = np.asarray([row[1] for row in rows], dtype=np.float32)
        if (features.shape[1] != 28 or not np.isfinite(features).all()
                or not np.isin(labels, (0., 1.)).all()):
            raise ValueError(f'{split} 的风险特征维度、数值或标签无效')
        if np.unique(labels).size != 2:
            raise ValueError(f'{split} 的风险标签缺少正例或反例')
        splits.append((features, labels, np.asarray([row[2] for row in rows])))
    return splits


def _cross_song_audio_indices(group, sizes):
    """Pair each validation row with a fixed donor from a different song."""
    if len(sizes) < 2:
        return None
    order = np.argsort(group, kind='stable')
    donors = np.empty_like(order)
    largest = int(sizes.max())
    if 2 * largest <= len(order):
        donors[order] = np.roll(order, largest)
        return donors
    # A majority song makes one-to-one pairing impossible; reuse other
    # songs' donors and still require every pair to be cross-song.
    blocks = np.split(order, np.cumsum(sizes)[:-1])
    for source, target in zip(blocks, blocks[1:] + blocks[:1]):
        donors[source] = np.resize(target, len(source))
    return donors


def _song_mean(errors, group, sizes):
    return float(np.mean(np.bincount(group, weights=errors) / sizes))


def train(bank, folder, *, epochs=15, batch_size=512, learning_rate=.0003,
          audit_samples=256, weight_decay=.01, grad_clip=1., progress=lambda **kw:None, control=lambda:None):
    bank,folder=Path(bank),Path(folder)
    manifest=json.loads((bank/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!=SCHEMA or manifest.get('bank_schema')!=2 or not manifest.get('complete'):
        raise ValueError('配置库未完成或与 0.4.0 不兼容')
    if audit_samples < 256:
        raise ValueError('正式训练至少需要 256 个训练谱段及独立验证无理标签')
    # Fail before spending time on checker labels / loading the entire bank.
    if not torch.cuda.is_available():
        raise RuntimeError('0.4.0 训练要求 CUDA；启动前检查失败，未生成标签或修改检查点')
    if epochs<1 or batch_size<1 or not np.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError('训练轮数、批次或学习率无效')
    progress(stage='load_features',batch=0,batches=0)
    with closing(sqlite3.connect(str(bank/'phrases.sqlite'))) as db:
        (tx,ty,tl,_), (vx,vy,vl,validation_songs) = _load_phrase_splits(db)
    prepare_risks(bank,folder,audit_samples,progress,control)
    with closing(sqlite3.connect(str(bank/'phrases.sqlite'))) as db:
        (raw_risk, risk_labels, _), (raw_risk_valid, risk_valid_labels, risk_kinds) = _load_risk_splits(db)
    torch.manual_seed(400); np.random.seed(400); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('0.4.0 训练要求 CUDA；不会偷偷切到 CPU 长时间训练')
    torch.set_float32_matmul_precision('high')
    model=PhrasePlanner().to(device)
    xm=tx.mean(0); xs=np.maximum(tx.std(0),.05)
    ym=ty.mean(0); ys=np.maximum(ty.std(0),.03)
    x=torch.tensor((tx-xm)/xs,device=device); y=torch.tensor((ty-ym)/ys,device=device)
    valid_x=torch.tensor((vx-xm)/xs,device=device); valid_y=torch.tensor((vy-ym)/ys,device=device)
    rmean=raw_risk.mean(0);rstd=np.maximum(raw_risk.std(0),.02)
    rx=torch.tensor((raw_risk-rmean)/rstd,device=device)
    ry=torch.tensor(risk_labels, device=device)
    rvx=torch.tensor((raw_risk_valid-rmean)/rstd,device=device)
    rvy=risk_valid_labels.astype(bool)
    train_truth=risk_labels.astype(bool)
    if not np.isfinite(weight_decay) or weight_decay<0 or not np.isfinite(grad_clip) or grad_clip<=0:raise ValueError('正则化或梯度裁剪参数无效')
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay,fused=True)
    amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=amp_dtype==torch.float16)
    positives=max(1,float(ry.sum())); negatives=max(1,float(len(ry)-ry.sum()))
    risk_pos_weight=torch.tensor(negatives/positives,device=device)
    start=time.monotonic(); best=None; history=[]
    # Baseline uses only difficulty-level neighbours, never validation targets.
    # Compute each level once, not once per validation phrase (~47k scans).
    baseline_by_level={}
    for level in np.unique(vl):
        control()
        neighbours=np.abs(tl-level)<=.5
        baseline_by_level[level]=ty[neighbours].mean(0) if np.any(neighbours) else ym
    baseline=np.stack([baseline_by_level[level] for level in vl])
    _, song_group, song_sizes = np.unique(validation_songs, return_inverse=True, return_counts=True)
    baseline_errors = np.abs((baseline-vy)/ys).mean(axis=1)
    baseline_error = float(baseline_errors.mean())
    baseline_song_error = _song_mean(baseline_errors, song_group, song_sizes)
    donors = _cross_song_audio_indices(song_group, song_sizes)
    wrong_audio_x = None
    if donors is not None:
        wrong_audio_x = valid_x.clone()
        wrong_audio_x[:, :240] = valid_x[torch.as_tensor(donors, device=device), :240]
    for epoch in range(1,epochs+1):
        model.train(); order=torch.randperm(len(x),device=device)
        epoch_loss = torch.zeros((), device=device)
        batches=(len(order)+batch_size-1)//batch_size
        for batch in range(batches):
            control()
            indices=order[batch*batch_size:(batch+1)*batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=amp_dtype):
                pred=model(x[indices]); reconstruction=fn.smooth_l1_loss(pred,y[indices])
                # Sample checker-labelled negatives/positives every optimiser
                # step instead of memorising the same tiny probe set wholesale.
                ri=torch.randint(0,len(rx),(min(512,len(rx)),),device=device)
                risk_loss=fn.binary_cross_entropy_with_logits(model.risk(rx[ri]).squeeze(-1),ry[ri],pos_weight=risk_pos_weight)
                loss=reconstruction+.45*risk_loss
            scaler.scale(loss).backward(); scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(),grad_clip)
            scaler.step(optimizer); scaler.update()
            epoch_loss += loss.detach()
            if batch%10==0 or batch+1==batches:
                train_loss = float(epoch_loss) / (batch + 1)
                progress(stage='train',epoch=epoch,epochs=epochs,batch=batch+1,batches=batches,
                         train_samples=len(tx),validation_samples=len(vx),learning_rate=optimizer.param_groups[0]['lr'],
                         samples_per_second=((epoch-1)*len(x)+min((batch+1)*batch_size,len(x)))/max(time.monotonic()-start,.001),
                         loss=train_loss,device=str(device),elapsed_seconds=time.monotonic()-start,
                         parameters=sum(p.numel() for p in model.parameters()),gpu_memory_gb=torch.cuda.max_memory_allocated()/2**30)
        model.eval()
        with torch.inference_mode():
            prediction=torch.cat([model(valid_x[i:i+batch_size]) for i in range(0,len(valid_x),batch_size)])
            errors = (prediction-valid_y).abs().mean(dim=1).cpu().numpy()
            val = float(errors.mean())
            val_song = _song_mean(errors, song_group, song_sizes)
            wrong_error = wrong_song_error = None
            if wrong_audio_x is not None:
                wrong = torch.cat([model(wrong_audio_x[i:i+batch_size])
                                   for i in range(0, len(wrong_audio_x), batch_size)])
                wrong_errors = (wrong-valid_y).abs().mean(dim=1).cpu().numpy()
                wrong_error = float(wrong_errors.mean())
                wrong_song_error = _song_mean(wrong_errors, song_group, song_sizes)
            train_logits=model.risk(rx).squeeze(-1).cpu().numpy()
            if not np.isfinite(train_logits).all():
                raise RuntimeError('训练风险预测出现 NaN/Inf，未发布当前轮次')
            # Calibrate only on training labels. The song-heldout validation
            # set remains untouched evidence that the learned rule generalises.
            candidates=np.unique(np.quantile(train_logits,np.linspace(.05,.95,37)))
            def balanced_at(threshold):
                guess=train_logits>threshold
                return .5*((guess[train_truth].mean() if train_truth.any() else 0)+((~guess[~train_truth]).mean() if (~train_truth).any() else 0))
            risk_threshold=float(max(candidates,key=balanced_at))
            risk_accuracy=float(((train_logits>risk_threshold)==train_truth).mean())
            risk_logits = model.risk(rvx).squeeze(-1).cpu().numpy()
            if not np.isfinite(risk_logits).all():
                raise RuntimeError('验证风险预测出现 NaN/Inf，未发布当前轮次')
            risk_pred = risk_logits > risk_threshold
            risk_by_kind={}
            for kind in np.unique(risk_kinds):
                mask=risk_kinds==kind; truth=rvy[mask]; guess=risk_pred[mask]
                risk_by_kind[str(kind)]=dict(samples=int(mask.sum()),positives=int(truth.sum()),
                    accuracy=float((guess==truth).mean()),false_negatives=int((truth & ~guess).sum()),
                    false_positives=int((~truth & guess).sum()))
        if not np.isfinite(val_song) or (wrong_song_error is not None and not np.isfinite(wrong_song_error)):
            raise RuntimeError('验证配置预测出现 NaN/Inf，未发布当前轮次')
        entry=dict(epoch=epoch,train_loss=train_loss,validation_mae=val,validation_song_mae=val_song,
                   metadata_baseline_mae=baseline_error,wrong_audio_mae=wrong_error,
                   metadata_baseline_song_mae=baseline_song_error,wrong_audio_song_mae=wrong_song_error,
                   audio_delta=wrong_error-val if wrong_error is not None else None,
                   audio_song_delta=wrong_song_error-val_song if wrong_song_error is not None else None,
                   audio_evidence=(wrong_song_error is not None and wrong_song_error>val_song*1.01
                                   and val_song<baseline_song_error),
                   risk_training_accuracy=risk_accuracy,risk_threshold=risk_threshold,
                   risk_validation_accuracy=float((risk_pred==rvy).mean()),risk_validation_by_kind=risk_by_kind)
        entry['risk_policy']=POLICY
        risk_gate=validation_gate(entry)
        improved = risk_gate['accepted'] and (best is None or val_song < best['validation_song_mae'])
        if improved:
            checkpoint=dict(schema=SCHEMA,model=model.state_dict(),bank=str(bank.resolve()),
                            x_mean=torch.tensor(xm),x_std=torch.tensor(xs),y_mean=torch.tensor(ym),y_std=torch.tensor(ys),
                            risk_mean=torch.tensor(rmean),risk_std=torch.tensor(rstd),risk_policy=POLICY,
                            epoch=epoch,evaluation=entry,parameters=sum(p.numel() for p in model.parameters()))
            temp=folder/'planner.tmp.pt'; torch.save(checkpoint,temp); temp.replace(folder/'planner.pt')
            best = entry
            atomic_json(folder/'ready.json',dict(schema=SCHEMA,checkpoint=str((folder/'planner.pt').resolve()),bank=str(bank.resolve()),
                trained=True,training_completed=False,validated_epoch=epoch,planned_epochs=epochs,quality_validated=True,
                selection_metric='validation_song_mae',best_validation_song_mae=val_song,
                parameters=sum(p.numel() for p in model.parameters()),warning='已完成验证的检查点可在停止任务后用于生成；未完成计划轮数'))
        history.append(entry)
        atomic_json(folder/'evaluation.json',dict(history=history,fields=FIELDS,
            note='风险验证按歌曲隔离；28维统计+时序占用特征不代替完整动态检查；真实导出仍执行 MaiMuriDX',
            train_samples=len(tx),validation_samples=len(vx),validation_songs=len(song_sizes),
            risk_labels=len(risk_labels),risk_policy=POLICY,risk_validation_labels=len(risk_valid_labels),
            selection_metric='validation_song_mae',best_epoch=best['epoch'] if best is not None else None,
            audio_evidence=best['audio_evidence'] if best is not None else False))
        progress(stage='validation',epoch=epoch,epochs=epochs,validation_mae=val,validation_song_mae=val_song,
                 wrong_audio_mae=wrong_error,best_epoch=best['epoch'] if best is not None else None)
    if best is None:
        raise RuntimeError('无理风险头未通过歌曲隔离验证，未发布规划器；请增加审计样本或检查规则特征')
    atomic_json(folder/'ready.json',dict(schema=SCHEMA,checkpoint=str((folder/'planner.pt').resolve()),bank=str(bank.resolve()),
                                      trained=True,training_completed=True,quality_validated=True,parameters=sum(p.numel() for p in model.parameters()),
                                      validated_epoch=best['epoch'],planned_epochs=epochs,selection_metric='validation_song_mae',
                                      best_validation_song_mae=best['validation_song_mae'],
                                      risk_policy=POLICY,warning='风险头已通过独立验证；整谱导出仍必须通过 MaiMuriDX 硬检查'))
    return dict(epochs=epochs,best_epoch=best['epoch'],best_validation_mae=best['validation_mae'],
                best_validation_song_mae=best['validation_song_mae'],
                parameters=sum(p.numel() for p in model.parameters()),device=str(device))
