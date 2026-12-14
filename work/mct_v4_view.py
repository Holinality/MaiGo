"""Shared presentation model for both GUIs; never invent unavailable metrics."""
import math


_SONG_STAGES = {'cache': '解析谱面与音频', 'mert': '提取 MERT 特征', 'structure': '识别音乐段落'}
_STAGES = {
    **_SONG_STAGES, 'idle': '待启动', 'starting': '启动任务', 'train': '训练',
    'validation': '验证', 'cache_verify': '核验切片缓存', 'cache-complete': '核验完成',
    'early_stopping': '早停', 'muri_labels': '无理标签检查', 'bank': '构建配置库',
    'load_features': '准备训练数据', 'cache-upgrade': '升级缓存',
    'cache-upgrade-audio': '升级音频缓存', 'cache-upgrade-plans': '升级小节标注',
}


def _duration(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return '—'
    if value < 60:
        return f'{math.ceil(value)} 秒'
    hours, minutes = divmod(round(value / 60), 60)
    return f'{hours} 小时 {minutes} 分' if hours else f'{minutes} 分钟'


def _percent(ratio):
    # A nearly finished batch is still running.
    return f'{math.floor(ratio * 1000) / 10:g}%'


def _cards(pairs):
    return [dict(label=key, value=value) for key, value in pairs]


def _preparation(p, stage, name, ratio):
    """The worker reuses a progress dict across phases, including old messages and counts."""
    batch, batches = p.get('batch') or 0, p.get('batches') or 0
    state = p.get('state')
    elapsed = p.get('elapsed_seconds')
    message = p.get('message') or name
    if stage in _SONG_STAGES:
        # The three operations alternate for each source. They share one clock
        # and the same count of previously inspected songs, even if excluded.
        title = '曲库切片进度'
        scanned = f'{batch:,} / {batches:,}' if batches else '—'
        average = elapsed / batch if batch and elapsed and elapsed > 0 else None
        # Avoid extrapolating model startup from the first few songs.
        eta = (average * (batches - batch)
               if state == 'running' and average and 10 <= batch < batches else None)
        if stage == 'cache' and batches and batch == batches:
            name = '保存切片索引'
        message = f'{name} · 已扫描 {scanned} 首' if batches else name
        note = '切片估时不含缓存核验、谱面标注和训练'
        pairs = [('已扫描曲目', scanned), ('已生成片段', _count(p.get('samples'))),
                 ('平均单曲耗时', f'{average:.1f} 秒' if average else '—'),
                 ('切片预计剩余', _duration(eta)), ('准备已用时间', _duration(elapsed)),
                 ('排除记录', _count(p.get('excluded'))), ('错误记录', _count(p.get('failures'))),
                 ('跳过曲尾空窗', _count(p['skipped_empty_tail'])) if 'skipped_empty_tail' in p else ('当前步骤', name)]
    else:
        # Verification and annotation inherit elapsed_seconds from the start
        # of setup, so there is no independent phase rate to extrapolate.
        title, note = name, '准备完成后开始训练'
        audit = p.get('cache_audit') or {}
        if stage == 'cache_verify':
            message = f'{name} · {batch:,} / {batches:,} 个片段' if batches else name
            pairs = [('已核验片段', _count(batch)), ('片段总数', _count(batches or None))]
        else:
            # No new batch count is sent while hand labels and scores are built.
            batches, ratio = 0, 0.
            pairs = [('已核验曲目', _count(audit.get('songs'))),
                     ('已核验片段', _count(audit.get('windows')))]
        pairs += [('准备已用时间', _duration(elapsed)), ('训练状态', '尚未开始')]
    if state in ('stopped', 'failed', 'interrupted'):
        message = p.get('error') or (p.get('message') if state == 'stopped' else None) or message
        note = ''
    return dict(stage=name, total=0., batch=ratio, message=message, metrics=_cards(pairs),
                progress_label=f'{title} · {_percent(ratio)}' if batches else title,
                progress_fraction=ratio, progress_note=note)


def _count(value):
    return '—' if value is None else f'{value:,}'


def _training_total(p, ratio):
    if p.get('state') == 'complete':
        return 1.
    epochs, epoch = p.get('epochs'), p.get('epoch')
    if not epochs or not epoch:
        return 0.
    train, validation = p.get('training_batches'), p.get('validation_batches')
    if train and validation and p.get('stage') in ('train', 'validation'):
        completed = train + ratio * validation if p['stage'] == 'validation' else ratio * train
        within_epoch = completed / (train + validation)
    else:
        # The legacy planner only reports validation once the round has ended.
        within_epoch = 1. if p.get('stage') == 'validation' else ratio
    return min(1., max(0., (epoch - 1 + within_epoch) / epochs))


def _training_cards(p, evaluation, contextual, total):
    history = evaluation.get('history') or []
    last = history[-1] if history else {}
    parts = p.get('loss_parts') or {}
    reach = (p.get('hand_reach') or {}).get('train') or {}
    elapsed, stage = p.get('elapsed_seconds'), p.get('stage')
    running = p.get('state') == 'running'
    speed = None
    if running and stage == 'train' and p.get('batch'):
        speed = p.get('tokens_per_second' if contextual else 'samples_per_second')
    eta_label, eta = '预计剩余', None
    if contextual and stage in ('train', 'validation'):
        # A resume keeps the old epoch cursor but starts a new wall clock.
        # Only the worker knows this phase's rate. Never extrapolate prior epochs.
        eta_label = '本轮训练剩余' if stage == 'train' else '本轮验证剩余'
        if running and 0 < (p.get('batch') or 0) < (p.get('batches') or 0):
            eta = p.get('eta_seconds' if stage == 'train' else 'validation_eta_seconds')
    elif running and elapsed and total > 0 and stage in ('train', 'validation'):
        eta = elapsed * (1 - total) / total

    def number(value, suffix='', digits=2):
        return '—' if value is None else f'{value:,.{digits}f}' + suffix

    def metric(key, digits=5):
        return number(p.get(key, last.get(key)), digits=digits)

    accuracy = last.get('risk_validation_accuracy')
    return _cards([
        ('训练损失', number(p.get('loss'), digits=5)),
        ('最近验证损失', metric('validation_loss')) if contextual else ('验证 MAE', metric('validation_mae')),
        ('训练速度', number(speed, ' tok/s' if contextual else ' 段/秒', 0)), (eta_label, _duration(eta)),
        ('本次训练已用时间', _duration(elapsed)), ('峰值显存', number(p.get('gpu_memory_gb'), ' GB')),
        ('训练片段', _count(p.get('train_samples', evaluation.get('train_samples')))),
        ('验证片段', _count(p.get('validation_samples', evaluation.get('validation_samples')))),
        ('当前学习率', number(p.get('learning_rate'), digits=6)), ('打乱音频 MAE', metric('wrong_audio_mae')),
        ('验证 Token CE', metric('validation_token_loss')), ('最佳 Epoch', metric('best_epoch', 0)),
        ('主副歌差值误差', metric('chorus_delta_mae')), ('音频对齐增益', metric('audio_alignment_gain')),
        ('MERT 谱面对齐', number(parts.get('mert_chart_alignment'), digits=5)),
        ('MERT 节奏对齐', number(parts.get('mert_rhythm_alignment'), digits=5)),
        ('MERT 反事实', number(parts.get('mert_counterfactual'), digits=5)),
        ('跨曲多样性比', metric('cross_song_diversity_ratio', 3)),
        ('手顺监督窗口', _count(p.get('hand_flow_windows'))), ('手顺落点对照数', _count(reach.get('pairs'))),
        ('验证手顺排序损失', metric('validation_hand_reach_loss')),
        ('风险验证准确率', number(accuracy * 100 if accuracy is not None else None, ' %', 1)),
        ('设备', p.get('device') or '—'),
    ])


def view(progress, evaluation):
    p = progress
    stage, state = p.get('stage', 'idle'), p.get('state')
    name = _STAGES.get(stage, stage)
    batch, batches = p.get('batch') or 0, p.get('batches') or 0
    ratio = min(1., max(0., batch / batches)) if batches else 0.
    if stage in _SONG_STAGES or stage in ('starting', 'cache_verify', 'cache-complete', 'load_features'):
        return _preparation(p, stage, name, ratio)

    contextual = (str(p.get('architecture', '')).startswith('mct-context-event-transformer')
                  or p.get('architecture') == 'context_transformer'
                  or str(p.get('operation', '')).startswith('transformer') or bool(p.get('training_batches')))
    epoch, epochs = p.get('epoch'), p.get('epochs')
    total = _training_total(p, ratio)
    label = f'计划训练进度 · {_percent(total)}' if epochs else name
    note = f'当前阶段进度 · {_percent(ratio)} · {name}' if batches else ''
    fraction = total if epochs else ratio
    message = p.get('message') or ''
    if stage in ('train', 'validation') and state not in ('stopped', 'failed'):
        message = ''
        if contextual and epoch and epochs:
            message = f'第 {epoch} / {epochs} 轮 · {name} {batch:,} / {batches:,} 批 · {_percent(ratio)}'
            note = ('本轮训练估时不含验证，达到早停条件可提前结束' if stage == 'train'
                    else '验证结束后更新最佳轮次和早停计数')
    if state == 'complete':
        label = '已提前结束' if stage == 'early_stopping' else '任务已完成'
        fraction, note = 1., ''
    elif state in ('stopped', 'failed', 'interrupted'):
        note = ''
    return dict(stage=name, total=total, batch=ratio, message=message,
                metrics=_training_cards(p, evaluation, contextual, total),
                progress_label=label, progress_fraction=fraction, progress_note=note)
