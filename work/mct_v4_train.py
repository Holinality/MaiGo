"""Train independent 0.4 weights, with song-heldout and wrong-audio evaluation."""
from collections import Counter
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
    db=sqlite3.connect(str(bank/'phrases.sqlite'))
    def load(split):
        rows=db.execute('SELECT x,y,level FROM phrases WHERE split=? AND beats=8',(split,)).fetchall()
        if not rows: raise ValueError(f'缺少 {split} 样本；不能用训练集伪装验证集')
        return (np.stack([np.frombuffer(r[0],np.float32) for r in rows]),
                np.stack([np.frombuffer(r[1],np.float32) for r in rows]),
                np.array([r[2] for r in rows]))
    tx,ty,tl=load('train'); vx,vy,vl=load('validation')
    for name,array in [('训练音频',tx),('训练目标',ty),('验证音频',vx),('验证目标',vy),('训练定数',tl),('验证定数',vl)]:
        if not np.isfinite(array).all():
            db.close(); raise ValueError(name+'存在 NaN/Inf，禁止训练及覆盖权重')
    db.close()
    prepare_risks(bank,folder,audit_samples,progress,control)
    db=sqlite3.connect(str(bank/'phrases.sqlite'))
    risk=db.execute("SELECT features,label FROM risk_probes WHERE policy=? AND split='train'",(POLICY,)).fetchall()
    risk_valid=db.execute("SELECT features,label,kind FROM risk_probes WHERE policy=? AND split='validation'",(POLICY,)).fetchall(); db.close()
    if not risk_valid: raise ValueError('缺少按歌曲隔离的风险验证集')
    if len({r[1] for r in risk})<2:
        raise ValueError('无理标签缺少正例或反例，不能训练有效的风险判别器')
    torch.manual_seed(400); np.random.seed(400); torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('0.4.0 训练要求 CUDA；不会偷偷切到 CPU 长时间训练')
    torch.set_float32_matmul_precision('high')
    model=PhrasePlanner().to(device)
    xm=tx.mean(0); xs=np.maximum(tx.std(0),.05)
    ym=ty.mean(0); ys=np.maximum(ty.std(0),.03)
    x=torch.tensor((tx-xm)/xs,device=device); y=torch.tensor((ty-ym)/ys,device=device)
    valid_x=torch.tensor((vx-xm)/xs,device=device); valid_y=torch.tensor((vy-ym)/ys,device=device)
    raw_risk=np.stack([np.frombuffer(r[0],np.float32) for r in risk]); rmean=raw_risk.mean(0);rstd=np.maximum(raw_risk.std(0),.02)
    rx=torch.tensor((raw_risk-rmean)/rstd,device=device)
    ry=torch.tensor([r[1] for r in risk],device=device,dtype=torch.float32)
    rvx=torch.tensor((np.stack([np.frombuffer(r[0],np.float32) for r in risk_valid])-rmean)/rstd,device=device)
    rvy=np.array([bool(r[1]) for r in risk_valid])
    if not np.isfinite(weight_decay) or weight_decay<0 or not np.isfinite(grad_clip) or grad_clip<=0:raise ValueError('正则化或梯度裁剪参数无效')
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=weight_decay,fused=True)
    amp_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=amp_dtype==torch.float16)
    positives=max(1,float(ry.sum())); negatives=max(1,float(len(ry)-ry.sum()))
    risk_pos_weight=torch.tensor(negatives/positives,device=device)
    start=time.monotonic(); best=float('inf'); history=[]
    # Baseline uses only difficulty-level neighbours, never validation targets.
    # Compute each level once, not once per validation phrase (~47k scans).
    baseline_by_level={}
    for level in np.unique(vl):
        control()
        neighbours=np.abs(tl-level)<=.5
        baseline_by_level[level]=ty[neighbours].mean(0) if np.any(neighbours) else ym
    baseline=np.stack([baseline_by_level[level] for level in vl])
    baseline_error=float(np.mean(np.abs((baseline-vy)/ys)))
    for epoch in range(1,epochs+1):
        model.train(); order=torch.randperm(len(x),device=device); losses=[]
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
            scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach()))
            if batch%10==0 or batch+1==batches:
                progress(stage='train',epoch=epoch,epochs=epochs,batch=batch+1,batches=batches,
                         train_samples=len(tx),validation_samples=len(vx),learning_rate=optimizer.param_groups[0]['lr'],
                         samples_per_second=((epoch-1)*len(x)+min((batch+1)*batch_size,len(x)))/max(time.monotonic()-start,.001),
                         loss=float(np.mean(losses)),device=str(device),elapsed_seconds=time.monotonic()-start,
                         parameters=sum(p.numel() for p in model.parameters()),gpu_memory_gb=torch.cuda.max_memory_allocated()/2**30)
        model.eval()
        with torch.inference_mode():
            prediction=torch.cat([model(valid_x[i:i+batch_size]) for i in range(0,len(valid_x),batch_size)])
            val=float(fn.l1_loss(prediction,valid_y))
            # Swap only audio channels, keep level, tier, tempo and position.
            # This probes audio dependence, not a shortcut through metadata.
            shuffled=valid_x.clone(); perm=torch.randperm(len(shuffled),device=device)
            shuffled[:,:240]=shuffled[perm,:240]
            wrong=torch.cat([model(shuffled[i:i+batch_size]) for i in range(0,len(shuffled),batch_size)])
            wrong_error=float(fn.l1_loss(wrong,valid_y))
            train_logits=model.risk(rx).squeeze(-1).cpu().numpy(); train_truth=(ry.cpu().numpy()>.5)
            # Calibrate only on training labels. The song-heldout validation
            # set remains untouched evidence that the learned rule generalises.
            candidates=np.unique(np.quantile(train_logits,np.linspace(.05,.95,37)))
            def balanced_at(threshold):
                guess=train_logits>threshold
                return .5*((guess[train_truth].mean() if train_truth.any() else 0)+((~guess[~train_truth]).mean() if (~train_truth).any() else 0))
            risk_threshold=float(max(candidates,key=balanced_at))
            risk_accuracy=float(((train_logits>risk_threshold)==train_truth).mean())
            risk_pred=(model.risk(rvx).squeeze(-1).cpu().numpy()>risk_threshold)
            risk_by_kind={}
            for kind in sorted({r[2] for r in risk_valid}):
                mask=np.array([r[2]==kind for r in risk_valid]); truth=rvy[mask]; guess=risk_pred[mask]
                risk_by_kind[kind]=dict(samples=int(mask.sum()),positives=int(truth.sum()),
                    accuracy=float((guess==truth).mean()),false_negatives=int((truth & ~guess).sum()),
                    false_positives=int((~truth & guess).sum()))
        entry=dict(epoch=epoch,train_loss=float(np.mean(losses)),validation_mae=val,
                   metadata_baseline_mae=baseline_error,wrong_audio_mae=wrong_error,
                   audio_delta=wrong_error-val,risk_training_accuracy=risk_accuracy,risk_threshold=risk_threshold,
                   risk_validation_accuracy=float((risk_pred==rvy).mean()),risk_validation_by_kind=risk_by_kind)
        entry['risk_policy']=POLICY
        history.append(entry); atomic_json(folder/'evaluation.json',dict(history=history,fields=FIELDS,
            note='风险验证按歌曲隔离；28维统计+时序占用特征不代替完整动态检查；真实导出仍执行 MaiMuriDX',
            train_samples=len(tx),validation_samples=len(vx),risk_labels=len(risk),
            risk_policy=POLICY,risk_validation_labels=len(risk_valid),
            audio_evidence=wrong_error>val*1.01 and val<baseline_error))
        progress(stage='validation',epoch=epoch,epochs=epochs,validation_mae=val,wrong_audio_mae=wrong_error)
        risk_gate=validation_gate(entry)
        if risk_gate['accepted'] and val < best:
            best=val
            checkpoint=dict(schema=SCHEMA,model=model.state_dict(),bank=str(bank.resolve()),
                            x_mean=torch.tensor(xm),x_std=torch.tensor(xs),y_mean=torch.tensor(ym),y_std=torch.tensor(ys),
                            risk_mean=torch.tensor(rmean),risk_std=torch.tensor(rstd),risk_policy=POLICY,
                            epoch=epoch,evaluation=entry,parameters=sum(p.numel() for p in model.parameters()))
            temp=folder/'planner.tmp.pt'; torch.save(checkpoint,temp); temp.replace(folder/'planner.pt')
            atomic_json(folder/'ready.json',dict(schema=SCHEMA,checkpoint=str((folder/'planner.pt').resolve()),bank=str(bank.resolve()),
                trained=True,training_completed=False,validated_epoch=epoch,planned_epochs=epochs,quality_validated=True,
                parameters=sum(p.numel() for p in model.parameters()),warning='已完成验证的检查点可在停止任务后用于生成；未完成计划轮数'))
    if not np.isfinite(best):
        raise RuntimeError('无理风险头未通过歌曲隔离验证，未发布规划器；请增加审计样本或检查规则特征')
    atomic_json(folder/'ready.json',dict(schema=SCHEMA,checkpoint=str((folder/'planner.pt').resolve()),bank=str(bank.resolve()),
                                      trained=True,training_completed=True,quality_validated=True,parameters=sum(p.numel() for p in model.parameters()),
                                      risk_policy=POLICY,warning='风险头已通过独立验证；整谱导出仍必须通过 MaiMuriDX 硬检查'))
    return dict(epochs=epochs,best_validation_mae=best,parameters=sum(p.numel() for p in model.parameters()),device=str(device))
