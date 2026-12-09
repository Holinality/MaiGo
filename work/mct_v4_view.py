"""Shared presentation model for both GUIs; never invent unavailable metrics."""
def view(progress,evaluation):
    p=progress;history=evaluation.get('history',[]);last=history[-1] if history else {}
    stage=p.get('stage','idle');epoch=p.get('epoch',0);epochs=p.get('epochs',0)
    ratio=min(1,max(0,p.get('batch',0)/p['batches'])) if p.get('batches') else 0
    total=min(1,max(0,(epoch if stage=='validation' else max(0,epoch-1)+ratio)/epochs)) if epochs else 0
    train_batches=p.get('training_batches',0);val_batches=p.get('validation_batches',0)
    if epochs and train_batches and val_batches and stage in ('train','validation'):
        completed=train_batches+ratio*val_batches if stage=='validation' else ratio*train_batches
        total=min(1,(max(0,epoch-1)+completed/(train_batches+val_batches))/epochs)
    if p.get('state')=='complete':total=1
    elapsed=p.get('elapsed_seconds');eta=elapsed*(1-total)/total if elapsed and total>0 and p.get('state')=='running' and stage in ('train','validation') else None
    def number(value,suffix='',digits=2):return '—' if value is None else f'{value:,.{digits}f}'+suffix
    contextual=str(p.get('architecture','')).startswith('mct-context-event-transformer')
    pairs=[('训练损失',number(p.get('loss'),digits=5)),('验证损失' if contextual else '验证 MAE',number(p.get('validation_loss') if contextual else last.get('validation_mae'),digits=5)),
        ('训练速度',number(p.get('tokens_per_second') if contextual else p.get('samples_per_second'),' tok/s' if contextual else ' 段/秒',0)),('预计剩余',number(eta/60 if eta is not None else None,' 分钟',1)),
        ('已用时间',number(elapsed/60 if elapsed is not None else None,' 分钟',1)),('峰值显存',number(p.get('gpu_memory_gb'),' GB')),
        ('训练片段',number(p.get('train_samples',evaluation.get('train_samples')),digits=0)),('验证片段',number(p.get('validation_samples',evaluation.get('validation_samples')),digits=0)),
        ('当前学习率',number(p.get('learning_rate'),digits=6)),('打乱音频 MAE',number(last.get('wrong_audio_mae'),digits=5)),
        ('验证 Token CE',number(p.get('validation_token_loss',last.get('validation_token_loss')),digits=5)),
        ('最佳 Epoch',number(p.get('best_epoch',last.get('best_epoch')),digits=0)),
        ('主副歌差值误差',number(p.get('chorus_delta_mae',last.get('chorus_delta_mae')),digits=5)),
        ('音频对齐增益',number(p.get('audio_alignment_gain',last.get('audio_alignment_gain')),digits=5)),
        ('MERT 谱面对齐',number(p.get('loss_parts',{}).get('mert_chart_alignment'),digits=5)),
        ('MERT 节奏对齐',number(p.get('loss_parts',{}).get('mert_rhythm_alignment'),digits=5)),
        ('MERT 反事实',number(p.get('loss_parts',{}).get('mert_counterfactual'),digits=5)),
        ('跨曲多样性比',number(p.get('cross_song_diversity_ratio',last.get('cross_song_diversity_ratio')),digits=3)),
        ('手顺监督窗口',number(p.get('hand_flow_windows'),digits=0)),
        ('手顺落点对照数',number((p.get('hand_reach') or {}).get('train',{}).get('pairs'),digits=0)),
        ('验证手顺排序损失',number(p.get('validation_hand_reach_loss',
                                    last.get('validation_hand_reach_loss')),digits=5)),
        ('风险验证准确率',number(last.get('risk_validation_accuracy')*100 if last.get('risk_validation_accuracy') is not None else None,' %',1)),
        ('设备',p.get('device','—'))]
    return dict(stage={'train':'训练','validation':'验证','cache_verify':'核验切片缓存','early_stopping':'早停','muri_labels':'无理标签检查','bank':'构建配置库','load_features':'读取训练数据'}.get(stage,stage),
                total=total,batch=ratio,message=p.get('message','') if stage not in ('train','validation') or p.get('state') in ('stopped','failed') else '',
                metrics=[dict(label=k,value=v) for k,v in pairs])
