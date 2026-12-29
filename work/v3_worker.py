"""GUI-managed v3 cache/training worker; cooperative controls and atomic state."""
import argparse, json, time, os, random, importlib.util, math, tempfile
import utf8_runtime
from pathlib import Path
from contextlib import nullcontext
from collections import deque

PROGRESS_INTERVAL_SECONDS = .5


class BatchProgress:
    """Wall-clock throughput and ETA for one training or validation phase."""
    def __init__(self, paused):
        self.last_step = time.perf_counter()
        self.last_paused = paused
        self.last_report = None
        self.recent = deque(maxlen=20)

    def advance(self, completed, total, paused, tokens=0):
        finished = time.perf_counter()
        elapsed = max(1e-6, finished - self.last_step - (paused - self.last_paused))
        self.last_step, self.last_paused = finished, paused
        first = self.last_report is None
        # The first batch includes DataLoader startup and potentially kernel
        # initialization. Report it, but don't multiply that cost by every batch.
        if not first:
            self.recent.append((elapsed, tokens))
            if completed < total and finished - self.last_report < PROGRESS_INTERVAL_SECONDS:
                return None
        self.last_report = finished
        remaining = max(0, total - completed)
        if first:
            speed = tokens / elapsed
            eta = None if remaining else 0.
        else:
            seconds = sum(step for step, _ in self.recent)
            speed = sum(count for _, count in self.recent) / seconds
            eta = remaining * seconds / len(self.recent)
        return dict(step_seconds=elapsed, tokens_per_second=speed, eta_seconds=eta)


def benchmark_layout(config, batches):
    accumulation = config['gradient_accumulation']
    warmup = config.get('benchmark_warmup_batches', max(8, accumulation))
    measured = config.get('benchmark_measure_batches', max(64, 2 * accumulation))
    if type(warmup) is not int or type(measured) is not int or not 0 <= warmup <= 4096 or not 1 <= measured <= 4096:
        raise ValueError('benchmark batch counts must be integers: warmup 0–4096, measured 1–4096')
    if 'benchmark_warmup_batches' not in config:
        reserved = measured if 'benchmark_measure_batches' in config else min(measured, 8)
        warmup = min(warmup, max(0, batches - reserved))
    if 'benchmark_measure_batches' not in config:
        measured = min(measured, max(1, batches - warmup))
    if warmup + measured > batches:
        raise ValueError(f'benchmark needs {warmup + measured} training batches; only {batches} available. '
                         'Use a larger cache or set benchmark_warmup_batches and benchmark_measure_batches.')
    return warmup, measured

def benchmark_statistics(steps):
    seconds = sum(step['seconds'] for step in steps)
    tokens = sum(step['tokens'] for step in steps)
    return dict(batches=len(steps), seconds=seconds, supervised_tokens=tokens,
                tokens_per_second=tokens / seconds if seconds else None,
                optimizer_updates=sum(step['optimizer_update'] for step in steps))

def accumulation_window_count(batch_index,batch_size,accumulation,samples):
    """Count windows in the optimizer update, including a short final batch."""
    capacity=batch_size*accumulation
    first_window=(batch_index//accumulation)*capacity
    return min(capacity,samples-first_window)

def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # Each writer owns its temporary file. Windows readers/scanners can briefly
    # deny replacement; keep the previous complete JSON and retry the rename.
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,
                prefix=path.name+'.',suffix='.tmp',delete=False) as stream:
            temp=Path(stream.name)
            json.dump(data,stream,ensure_ascii=False,indent=2)
            stream.flush()
        for attempt in range(7):
            try:
                os.replace(temp,path)
                return
            except OSError as exc:
                if not (isinstance(exc,PermissionError) or getattr(exc,'winerror',None) in (5,32,33)) or attempt==6:
                    raise
                time.sleep(min(.025*2**attempt,.2))
    finally:
        if temp is not None:
            try:temp.unlink(missing_ok=True)
            except OSError:pass

class StopJob(Exception): pass

class Reporter:
    def __init__(self,output):
        self.output=output;self.started=time.time();self.last={};self.paused=0;self.write_warning_at=0
        self._paused_at=None
    def update(self,**data):
        now=time.time()
        active_until=self._paused_at if self._paused_at is not None else now
        self.last.update(data);self.last.update(updated=now,elapsed_seconds=max(0.,active_until-self.started-self.paused))
        try:
            atomic(self.output/'progress.json',self.last)
        except OSError as exc:
            # Telemetry is best-effort, unlike controls/config/checkpoints.
            # A locked GUI status file must not discard the in-memory cache.
            if time.monotonic()-self.write_warning_at>30 or data.get('state') in ('completed','failed','stopped'):
                print(f'WARNING: progress persistence failed; task continues: {exc}',flush=True)
                self.write_warning_at=time.monotonic()
        if data.get('state') in ('completed','failed','stopped'):
            # Separate terminal marker lets the GUI recover even when the
            # regularly polled progress.json remains locked.
            try:atomic(self.output/'result.json',self.last)
            except OSError as exc:print(f'WARNING: terminal status persistence failed: {exc}',flush=True)
    def control(self):
        while True:
            try: action=json.loads((self.output/'control.json').read_text(encoding='utf-8'))['action']
            except (OSError,ValueError,KeyError,TypeError): action=None
            # Missing controls are normal on startup. Once paused, a temporary
            # file lock or malformed read must not act as an explicit resume.
            if action not in ('pause','run','stop'):
                action='pause' if self._paused_at is not None else 'run'
            if action!='pause':
                was_paused=self._paused_at is not None
                if was_paused:
                    self.paused+=time.time()-self._paused_at
                    self._paused_at=None
                if action=='stop':raise StopJob()
                if was_paused:self.update(state='running')
                return
            if self._paused_at is None:self._paused_at=time.time()
            self.update(state='paused');time.sleep(.3)

def hardware(torch):
    cuda=torch.cuda.is_available()
    capability=list(torch.cuda.get_device_capability()) if cuda else None
    modern=bool(capability and capability[0]>=7)
    return dict(torch=torch.__version__,cuda_version=torch.version.cuda,cuda=cuda,
        gpu=torch.cuda.get_device_name(0) if cuda else None,
        capability=capability,
        bf16=cuda and torch.cuda.is_bf16_supported(),cudnn=torch.backends.cudnn.version(),
        compile_available=importlib.util.find_spec('triton') is not None,
        amp_mode='bf16' if cuda and torch.cuda.is_bf16_supported() else ('fp16' if modern else 'fp32'),
        fused_optimizer=modern,
        attention_backend='flash/mem-efficient/math' if modern else 'math (Maxwell-safe)',
        fp8='未启用：需要专用训练实现与数值验证',tensorrt='推理后端，不用于此训练')

def _training_checkpoint(path):
    """A missing or stale sidecar must never drop the trained song head."""
    import torch
    from model_registry import require_training_checkpoint
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    require_training_checkpoint(checkpoint)
    return checkpoint


def train(config,cache,output,report,benchmark=False,*,cache_audit=None):
    # Reject inference bundles before loading data or allocating CUDA memory.
    from checkpoint_store import read as read_sidecar
    from model_registry import require_training_checkpoint
    for key in ('resume', 'init_checkpoint'):
        if config.get(key):
            require_training_checkpoint(read_sidecar(Path(config[key]).with_suffix('.json')))
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from dataclasses import asdict
    from train_syntax_v3 import SyntaxDataset,collate,SyntaxTransformer,ModelConfig
    from musical_model import MusicalChartTransformer,musical_loss
    from chart_schema_v3 import SCHEMA,ALPHABET
    from context_transformer_v4 import (ContextChartTransformer,ContextChartTransformer043,
                                        ContextChartTransformer060,MERTModelConfig)
    architecture=config.get('architecture')
    contextual=architecture in (ContextChartTransformer.architecture,
                                ContextChartTransformer043.architecture,
                                ContextChartTransformer060.architecture)
    multiscale=architecture in (ContextChartTransformer043.architecture,
                                ContextChartTransformer060.architecture)
    mert_mode=architecture==ContextChartTransformer060.architecture
    checkpoint_schema=architecture if contextual else SCHEMA
    catalog_digest=None
    if contextual:
        import hashlib
        catalog_digest=hashlib.sha256(Path(config['catalog_audit']).read_bytes()).hexdigest()
    seed=20260904
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(4)
    legacy_sampling='tempo-song-weighted-replacement-v1'
    fresh_sampling='song-interleave-once-v1'
    sampling_policy=fresh_sampling if contextual else None
    from training_schedule import (CAUSAL_SUFFIX_POLICY, EARLY_STOPPING_PATIENCE,
                                   LR_MIN_RATIO, LR_WARMUP_FRACTION, learning_rate_factor,
                                   validation_decision)
    causal_prefix_policy=config.get('causal_prefix_policy',CAUSAL_SUFFIX_POLICY) if contextual else 'off'
    reference_policy='verified-only-v1'
    from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE,validate_profile,teacher_mix,initialize_weights
    learning_profile=validate_profile(
        config.get('learning_profile') or (ENHANCED_PROFILE if mert_mode else BASE_PROFILE)
    )
    from audio_padding_v4 import DUAL_LENGTH_AWARE_AUDIO,LEGACY_AUDIO,LENGTH_AWARE_AUDIO,validate_audio_policy
    default_padding=DUAL_LENGTH_AWARE_AUDIO if mert_mode else LENGTH_AWARE_AUDIO
    audio_padding_policy=validate_audio_policy(config.get('audio_padding_policy',default_padding)) if contextual else LEGACY_AUDIO
    from plan_context_policy import LEGACY_PLAN_CONTEXT,AUDIO_PLAN_CONTEXT,validate_plan_context
    plan_context_policy=validate_plan_context(config.get('plan_context_policy',AUDIO_PLAN_CONTEXT)) if contextual else LEGACY_PLAN_CONTEXT
    from chart_geometry_v4 import GEOMETRY_POLICY,LEGACY_GEOMETRY
    geometry_policy=config.get('geometry_policy',GEOMETRY_POLICY) if contextual else LEGACY_GEOMETRY
    if contextual:
        from reference_context_v4 import REFERENCE_POLICY, LEGACY_POLICY
        reference_policy=config.get('reference_policy',REFERENCE_POLICY)
        if config.get('resume'):
            # Old exact resumes retain their original reference inputs.
            sidecar=read_sidecar(Path(config['resume']).with_suffix('.json'))
            reference_policy=sidecar.get('reference_policy',LEGACY_POLICY)
            learning_profile=validate_profile(sidecar.get('learning_profile') or BASE_PROFILE)
            audio_padding_policy=validate_audio_policy(sidecar.get('audio_padding_policy') or LEGACY_AUDIO)
            plan_context_policy=validate_plan_context(sidecar.get('plan_context_policy') or LEGACY_PLAN_CONTEXT)
            geometry_policy=sidecar.get('geometry_policy') or LEGACY_GEOMETRY
            causal_prefix_policy=sidecar.get('causal_prefix_policy','off')
    if contextual:
        from context_dataset_v4 import (ContextDataset, MERTContextDataset,
                                        SongInterleaveSampler, collate, mert_collate)
        from context_training_loss import context_loss as musical_loss, displaced_bar_audio
        from context_objective_version import (ARTICULATION_DISTRIBUTION_OBJECTIVES, OBJECTIVE_VERSION,
                                               HAND_FLOW_OBJECTIVES, FIXED_CLOCK_OBJECTIVES, HAND_REACH_OBJECTIVES,
                                               TEMPO_HAND_OBJECTIVE,
                                               SAMPLEWISE_OBJECTIVES,
                                               LEGACY_OBJECTIVE_VERSION,SUPPORTED_OBJECTIVES,uses_audio_objective)
        from musical_structure import MULTISCALE_AUDIO_SCHEMA
        bar_schema=MULTISCALE_AUDIO_SCHEMA if multiscale else 'bar-mean80-v1'
        if mert_mode:
            cache_schema=json.loads((Path(cache)/'schema.json').read_text(encoding='utf-8'))
            from mert_audio import validate_schema as validate_mert_schema
            try:
                mert_contract=validate_mert_schema(cache_schema)
            except ValueError as exc:
                raise ValueError(
                    '0.6 MERT architecture requires a complete MERT feature cache'
                ) from exc
            if cache_audit is None:
                from mert_cache_audit import verify_training_cache
                cache_audit=verify_training_cache(cache,report)
        else:
            cache_schema={}
        dataset_class=MERTContextDataset if mert_mode else ContextDataset
        collate_fn=mert_collate if mert_mode else collate
        train_data=dataset_class(cache,'train',config['catalog_audit'],bar_schema,reference_policy,
                                 learning_profile,geometry_policy,causal_prefix_policy)
        val_data=dataset_class(cache,'validation',config['catalog_audit'],bar_schema,reference_policy,
                               learning_profile,geometry_policy,'off')
    else:
        cache_schema=json.loads((Path(cache)/'schema.json').read_text(encoding='utf-8'))
        if cache_schema.get('bar_audio_schema','bar-mean80-v1')!='bar-mean80-v1':
            raise ValueError('V3 不能使用 0.4.3 的 112 维小节缓存；请选择原 V3 缓存')
        train_data=SyntaxDataset(cache,'train');val_data=SyntaxDataset(cache,'validation')
    if not len(train_data) or (not benchmark and not len(val_data)):
        raise ValueError('训练/验证集为空：必须先完整切片，测试缓存不能当正式训练集')
    hw=hardware(torch)
    if not hw['cuda']: raise RuntimeError('CUDA 不可用，拒绝意外启动长时间 CPU 训练')
    modern=hw['capability'][0]>=7
    torch.set_float32_matmul_precision('high')
    torch.backends.cuda.matmul.allow_tf32=hw['capability'][0]>=8
    torch.backends.cudnn.allow_tf32=hw['capability'][0]>=8
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.enable_flash_sdp(modern)
    torch.backends.cuda.enable_mem_efficient_sdp(modern)
    torch.backends.cuda.enable_cudnn_sdp(modern)
    torch.backends.cuda.enable_math_sdp(True)
    model_config_class=MERTModelConfig if mert_mode else ModelConfig
    try:
        model_config=model_config_class(**dict(config.get('model_config') or {}))
    except TypeError as exc:
        raise ValueError('检查点模型结构参数不兼容') from exc
    if contextual:
        model_class=(ContextChartTransformer060 if mert_mode else
                     ContextChartTransformer043 if multiscale else ContextChartTransformer)
        model=model_class(model_config,learning_profile,audio_padding_policy,plan_context_policy).cuda()
    else:
        model_class=MusicalChartTransformer
        model=model_class(model_config).cuda()
    if config.get('init_checkpoint'):
        source_weights=_training_checkpoint(config['init_checkpoint'])
        if source_weights.get('schema')!=checkpoint_schema or source_weights.get('alphabet')!=ALPHABET:
            raise ValueError('后训练初始检查点架构或词表不兼容')
        if mert_mode:
            try:
                source_contract=validate_mert_schema(source_weights)
            except ValueError as exc:
                raise ValueError('后训练初始检查点缺少完整 MERT 身份') from exc
            if source_contract!=mert_contract:
                raise ValueError('后训练初始检查点的 MERT 编码器与切片缓存不一致')
        if source_weights.get('model_config')!=asdict(model_config):
            raise ValueError('后训练初始检查点模型结构不兼容')
        if contextual:initialize_weights(model,source_weights,learning_profile)
        else:model.load_state_dict(source_weights['model'],strict=True)
        del source_weights
    use_amp=hw['amp_mode']!='fp32'
    dtype=torch.bfloat16 if hw['amp_mode']=='bf16' else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=hw['amp_mode']=='fp16')
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],fused=hw['fused_optimizer'])
    metadata=dict(schema=checkpoint_schema,alphabet=ALPHABET,model_config=asdict(model_config),hardware=hw,
                  model_version=getattr(model_class,'release_version',None),
                  config=config,parameters=sum(p.numel() for p in model.parameters()),
                  initialized_from=config.get('init_checkpoint'))
    # A model's public name is independent of the architecture/app version.
    for key in ('model_name', 'model_family', 'model_revision'):
        if config.get(key) is not None:
            label=config[key]
            if not isinstance(label,str) or not label.strip() or len(label)>80 or any(ord(c)<32 for c in label):
                raise ValueError('Invalid model identity: '+key)
            metadata[key]=label.strip()
    effective_objective=OBJECTIVE_VERSION if contextual else None
    if contextual:
        metadata['objective_version']=effective_objective
        metadata['sampling_policy']=sampling_policy
        metadata['reference_policy']=reference_policy
        metadata['learning_profile']=learning_profile
        metadata['audio_padding_policy']=audio_padding_policy
        metadata['plan_context_policy']=plan_context_policy
        metadata['geometry_policy']=geometry_policy
        metadata['causal_prefix_policy']=causal_prefix_policy
        metadata['lr_schedule']='warmup-cosine-v1'
        metadata['early_stopping_patience']=int(config.get('early_stopping_patience',EARLY_STOPPING_PATIENCE))
        metadata['sustain_active_windows']=getattr(train_data,'sustain_active_windows',0)
        metadata['sustain_truncated_actions']=getattr(train_data,'sustain_truncated_actions',0)
        if mert_mode:
            metadata.update(mert_contract)
            metadata['cache_audit']=cache_audit
    first_epoch=1;skip_batches=0;updates=0;restored_rng=None;resumed_totals=(0,0);restored_extra=None
    restored_score_feedback=None
    best_score=None;best_epoch=0;bad_validation_epochs=0;resume_lr_total_updates=None
    teacher_decay_epochs=config['epochs']
    if config.get('resume'):
        checkpoint=_training_checkpoint(config['resume'])
        if checkpoint.get('schema')!=checkpoint_schema or checkpoint.get('alphabet')!=ALPHABET:
            raise ValueError('不能续训 v2 或不兼容的检查点')
        if mert_mode:
            try:
                checkpoint_contract=validate_mert_schema(checkpoint)
            except ValueError as exc:
                raise ValueError('续训检查点缺少完整 MERT 身份') from exc
            if checkpoint_contract!=mert_contract:
                raise ValueError('续训检查点的 MERT 编码器与切片缓存不一致')
        if contextual:
            if (checkpoint.get('reference_policy') or LEGACY_POLICY)!=reference_policy:
                raise ValueError('检查点与旁车的参考片段策略不匹配')
            if (checkpoint.get('audio_padding_policy') or LEGACY_AUDIO)!=audio_padding_policy:
                raise ValueError('检查点与旁车文件音频策略不匹配，拒绝改变续训行为')
            if (checkpoint.get('plan_context_policy') or LEGACY_PLAN_CONTEXT)!=plan_context_policy:
                raise ValueError('检查点与旁车文件规划通路不匹配，拒绝改变续训行为')
            if (checkpoint.get('geometry_policy') or LEGACY_GEOMETRY)!=geometry_policy:
                raise ValueError('检查点与旁车 D8 策略不匹配')
            if (checkpoint.get('causal_prefix_policy') or 'off')!=causal_prefix_policy:
                raise ValueError('检查点与旁车文件因果后缀策略不匹配')
            effective_objective=checkpoint.get('objective_version') or LEGACY_OBJECTIVE_VERSION
            if effective_objective not in SUPPORTED_OBJECTIVES:
                raise ValueError('检查点训练目标未知，拒绝混合续训')
            sampling_policy=checkpoint.get('sampling_policy',legacy_sampling)
            if sampling_policy not in (legacy_sampling,fresh_sampling):
                raise ValueError('检查点采样策略未知，拒绝改变续训批次顺序')
            metadata['objective_version']=effective_objective
            metadata['sampling_policy']=sampling_policy
            metadata['causal_prefix_policy']=causal_prefix_policy
            metadata['early_stopping_patience']=int(config.get('early_stopping_patience',EARLY_STOPPING_PATIENCE))
        if contextual and checkpoint.get('catalog_sha256')!=catalog_digest:
            raise ValueError('续训定数/类型核对快照已变化，请使用原快照')
        if checkpoint.get('cache')!=str(cache.resolve()): raise ValueError('续训必须使用相同缓存')
        if checkpoint.get('training_layout')!=[config['batch_size'],config['gradient_accumulation']]:
            raise ValueError('批次内续训必须保持 Batch 和梯度累积不变')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        for group in optimizer.param_groups:
            group['lr']=config['learning_rate'];group['weight_decay']=config['weight_decay']
        scaler.load_state_dict(checkpoint.get('scaler',{}))
        from checkpoint_store import validation_for_resume
        first_epoch,skip_batches,loss_sum,token_count,prior_validation=validation_for_resume(checkpoint,config['resume'])
        resumed_totals=(loss_sum,token_count)
        updates=checkpoint['updates']
        metadata['initialized_from']=checkpoint.get('initialized_from')
        for key in ('model_name', 'model_family', 'model_revision'):
            if key not in metadata and checkpoint.get(key):
                metadata[key]=checkpoint[key]
        restored_score_feedback=(checkpoint.get('score_training') or {}).get('feedback')
        resume_lr_total_updates=checkpoint.get('lr_total_updates')
        teacher_decay_epochs=checkpoint.get('teacher_decay_epochs',config['epochs'])
        if first_epoch > config['epochs']:
            raise ValueError('检查点已完成所填总轮数，请增加总轮数后续训；不会从头重训')
        restored_rng=(checkpoint['rng_cpu'],checkpoint['rng_cuda'])
        restored_extra=(checkpoint.get('rng_python'),checkpoint.get('rng_numpy'))
        best_score=prior_validation.get('best_validation_loss')
        best_epoch=prior_validation.get('best_epoch',0)
        bad_validation_epochs=prior_validation.get('bad_validation_epochs',0)
        resume_fast = checkpoint.get('fast_training',False)
        del checkpoint
    if contextual and causal_prefix_policy not in ('off',CAUSAL_SUFFIX_POLICY):
        raise ValueError('未知因果后缀训练策略')
    patience=int(config.get('early_stopping_patience',EARLY_STOPPING_PATIENCE))
    if patience<1 or patience>50:
        raise ValueError('早停耐心值必须为 1–50 轮')
    if contextual and config.get('objective_version',effective_objective)!=effective_objective:
        raise ValueError('任务记录与当前训练目标不一致，请从训练工作台重新启动')
    samplewise_loss=contextual and effective_objective in SAMPLEWISE_OBJECTIVES
    # Batching and the shorter probe change dropout RNG. Resume the original
    # policy, including for checkpoints from before this flag existed.
    fast_training = bool(mert_mode and samplewise_loss and
                         (resume_fast if config.get('resume') else config.get('fast_training', True)))
    if fast_training:
        from training_fast import displaced_bars,training_inputs
        displaced_bar_audio=displaced_bars
        train_data.fast_io=val_data.fast_io=True
    if contextual:
        metadata['fast_training'] = fast_training
    hand_reach=contextual and effective_objective in HAND_REACH_OBJECTIVES
    tempo_training=contextual and effective_objective==TEMPO_HAND_OBJECTIVE
    loss_basis='chart_windows' if samplewise_loss else 'tokens'
    metadata['loss_basis']=loss_basis
    if contextual and effective_objective in HAND_FLOW_OBJECTIVES:
        report.update(stage='load_features',message='正在标注相邻切片的实际落点衔接')
        for dataset in (train_data,val_data):
            dataset.prepare_hand_flow()
    hand_flow_windows=(sum(bool(r.get('hand_flow_positions')) for r in train_data.records)
                       if contextual and effective_objective in HAND_FLOW_OBJECTIVES else 0)
    hand_flow_boundaries=(sum(bool(r.get('hand_flow_boundary')) for r in train_data.records)
                          if contextual and effective_objective in HAND_FLOW_OBJECTIVES else 0)
    if hand_reach:
        report.update(stage='load_features',message='正在标注短间隔双押及占手后的外键替代')
        metadata['hand_reach']=dict(train=train_data.prepare_hand_reach(tempo=tempo_training),
                                    validation=val_data.prepare_hand_reach(tempo=tempo_training))
    if contextual and effective_objective in FIXED_CLOCK_OBJECTIVES:
        report.update(stage='load_features', message='正在用 MaiMuriDX 标注固定采音的 Slide 撞键位置')
        metadata['fixed_clock'] = dict(train=train_data.prepare_fixed_clock(),
                                       validation=val_data.prepare_fixed_clock())
    if (contextual and effective_objective in ARTICULATION_DISTRIBUTION_OBJECTIVES
            and hasattr(train_data,'prepare_score_training')):
        report.update(stage='load_features', message='正在按采音、手顺和配置衔接评分调整训练片段权重')
        from quality_score_training import collect_generation_feedback
        feedback=(restored_score_feedback if restored_score_feedback is not None else
                  collect_generation_feedback(Path(__file__).parents[1]/'output-mct-v4'/'generated',
                                              architecture=checkpoint_schema,
                                              held_out_audio=getattr(train_data,'held_out_audio',())))
        def score_progress(completed,total):
            report.update(stage='load_features',
                          message=f'训练评分已处理 {completed}/{total} 张谱面')
        metadata['score_training']=train_data.prepare_score_training(
            feedback=feedback,
            legacy_hand_flow=effective_objective not in HAND_REACH_OBJECTIVES,
            score_cache=Path(__file__).parents[1]/'output-mct-v4'/'score-cache',
            progress=score_progress)
    atomic(output/'metadata.json',metadata)
    report.update(train_samples=len(train_data),validation_samples=len(val_data),device=hw['gpu'],
                  parameters=metadata['parameters'],architecture=checkpoint_schema,learning_profile=learning_profile,
                  objective_version=effective_objective,loss_basis=loss_basis,
                  sustain_active_windows=getattr(train_data,'sustain_active_windows',0),
                  hand_flow_windows=hand_flow_windows,hand_flow_boundaries=hand_flow_boundaries,
                  hand_reach=metadata.get('hand_reach'),
                  fixed_clock=metadata.get('fixed_clock'),score_training=metadata.get('score_training'))
    epochs=config['epochs'];accum=config['gradient_accumulation']
    warmup_fraction=float(config.get('warmup_fraction',LR_WARMUP_FRACTION))
    min_lr_ratio=float(config.get('min_lr_ratio',LR_MIN_RATIO))
    batch_size=config['batch_size']
    train_samples=len(train_data)
    batches_per_epoch=max(1,math.ceil(train_samples/batch_size))
    total_updates=max(1,math.ceil(batches_per_epoch/accum)*epochs)
    if resume_lr_total_updates is not None:
        total_updates=max(1,int(resume_lr_total_updates))
    learning_rate_factor(0,total_updates,warmup_fraction=warmup_fraction,min_ratio=min_lr_ratio)
    # Compilation is optional; eager CUDA remains available on unsupported Windows setups.
    forward=model
    if config.get('compile'):
        if not hw['compile_available']: raise ValueError('未安装可用 Triton，关闭 compile 后可用 CUDA/SDPA 训练')
        forward=torch.compile(model,dynamic=True)
    def validation_state():
        return dict(best_validation_loss=best_score,best_epoch=best_epoch,bad_validation_epochs=bad_validation_epochs)

    snapshot_seconds=0.
    def save(next_epoch,next_batch,*,pending_validation=None):
        nonlocal snapshot_seconds
        start_save=time.perf_counter()
        try:
            return write_checkpoint(next_epoch,next_batch,pending_validation=pending_validation)
        finally:
            snapshot_seconds+=time.perf_counter()-start_save

    def write_checkpoint(next_epoch,next_batch,*,pending_validation=None):
        value=dict(schema=checkpoint_schema,alphabet=ALPHABET,model_config=asdict(model_config),cache=str(cache.resolve()),
                   model_version=getattr(model_class,'release_version',None),
                   catalog_audit=config.get('catalog_audit'),catalog_sha256=catalog_digest,generation_validated=False if contextual else None,
                   initialized_from=metadata['initialized_from'],
                   training_layout=[config['batch_size'],config['gradient_accumulation']],
                   model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                   next_epoch=next_epoch,next_batch=next_batch,updates=updates,
                   train_loss_sum=total if next_batch else 0,train_tokens=tokens_total if next_batch else 0,
                   rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(),
                   rng_python=random.getstate(),rng_numpy=np.random.get_state(),validation_state=validation_state())
        value.update({key:metadata[key] for key in ('model_name','model_family','model_revision') if key in metadata})
        if contextual:
            if pending_validation:
                value['pending_validation']=pending_validation
            value['fast_training']=fast_training
            value['objective_version']=effective_objective
            if 'score_training' in metadata:
                value['score_training']=metadata['score_training']
            value['sampling_policy']=sampling_policy
            value['reference_policy']=reference_policy
            value['learning_profile']=learning_profile
            value['audio_padding_policy']=audio_padding_policy
            value['plan_context_policy']=plan_context_policy
            value['geometry_policy']=geometry_policy
            value['causal_prefix_policy']=causal_prefix_policy
            value['lr_schedule']='warmup-cosine-v1'
            value['warmup_fraction']=warmup_fraction
            value['min_lr_ratio']=min_lr_ratio
            value['early_stopping_patience']=patience
            value['lr_total_updates']=total_updates
            if mert_mode:
                value.update(mert_contract)
            value['plan_context_updates']=updates if plan_context_policy==AUDIO_PLAN_CONTEXT else 0
            value['enhanced_updates']=updates if learning_profile==ENHANCED_PROFILE else 0
            value['sustain_active_windows']=getattr(train_data,'sustain_active_windows',0)
            value['teacher_decay_epochs']=teacher_decay_epochs
            from checkpoint_store import save as save_snapshot
            saved=save_snapshot(value,output)
            report.update(checkpoint=str(saved),saved_updates=updates,checkpoint_saved_at=time.time())
            return saved
        else:
            temp=output/'latest.tmp.pt';torch.save(value,temp);temp.replace(output/'latest.pt')
            return output/'latest.pt'
    workers=config['num_workers']
    def loader(data,epoch,shuffle,skip=0):
        generator=torch.Generator().manual_seed(seed+epoch)
        layout=dict(batch_size=config['batch_size'],shuffle=shuffle)
        if contextual and shuffle:
            from torch.utils.data import WeightedRandomSampler,BatchSampler
            sampler=(SongInterleaveSampler(data.records,seed+epoch) if sampling_policy==fresh_sampling else
                     WeightedRandomSampler(data.sample_weights(),len(data),replacement=True,generator=generator))
            batches=BatchSampler(sampler,config['batch_size'],False)
            if fast_training:
                from training_fast import UpdateBatches
                batches=UpdateBatches(batches,data.records,accum)
            if skip:
                from resume_sampler import SkipBatches
                batches=SkipBatches(batches,skip)
            layout=dict(batch_sampler=batches)
        elif skip:
            from torch.utils.data import RandomSampler,BatchSampler
            from resume_sampler import SkipBatches
            layout=dict(batch_sampler=SkipBatches(BatchSampler(RandomSampler(data,generator=generator),config['batch_size'],False),skip))
        return DataLoader(data,**layout,collate_fn=collate_fn if contextual else collate,
            num_workers=workers,pin_memory=True,
            # Epoch-dependent geometry/context augmentation must reach workers.
            persistent_workers=workers>0 and not contextual,
            **({'prefetch_factor':2} if workers else {}),generator=generator)
    epoch=first_epoch;next_batch=skip_batches;pending=0
    initial_updates = updates
    lr_factor=learning_rate_factor(
        updates,total_updates,warmup_fraction=warmup_fraction,min_ratio=min_lr_ratio)
    benchmark_steps=[];kernel_names=[]
    # Training budget excludes cache construction and model initialization.
    report.started=time.time();report.paused=0
    report.update(stage='train',elapsed_seconds=0,batch=0,batches=0,message='')
    if contextual:report.update(audio_padding_policy=audio_padding_policy)
    if contextual:report.update(plan_context_policy=plan_context_policy)
    if contextual:report.update(causal_prefix_policy=causal_prefix_policy,lr_schedule='warmup-cosine-v1',
                                early_stopping_patience=patience)
    if contextual and learning_profile==ENHANCED_PROFILE and not getattr(train_data, 'sustain_active_windows', 0):
        warning='当前没有跨切片的长按或 Slide。检查点仍可继续训练，生成前需要缩短切片并包含长音，或用基础机制新训。'
        report.update(training_warning=warning)
        print('WARNING: '+warning,flush=True)
    elif contextual and not config.get('resume') and not config.get('init_checkpoint') and config['learning_rate']<=2e-5:
        warning='当前是从零训练，学习率不高于 2e-5；这不是后训练。若想接已有模型学习，请选择后训练及初始检查点。'
        report.update(training_warning=warning)
        print('WARNING: '+warning,flush=True)
    try:
        for epoch in range(first_epoch,epochs+1):
            epoch_start=time.perf_counter()-report.paused
            snapshot_seconds=0.
            skipped=skip_batches if epoch==first_epoch else 0
            next_batch=skipped
            epoch_checkpoint=None
            train_data.epoch=epoch
            training=loader(train_data,epoch,True,skipped)
            training_batches=len(training)+skipped
            if benchmark:
                warmup_batches,measure_batches=benchmark_layout(config,len(training))
                validation_loader=()
                if not warmup_batches:torch.cuda.reset_peak_memory_stats()
            else:
                validation_loader=loader(val_data,epoch,False)
            report.update(stage='train',epoch=epoch,epochs=epochs,batch=skipped,batches=training_batches,
                          training_batches=training_batches,validation_batches=len(validation_loader),
                          eta_seconds=None,validation_eta_seconds=None,tokens_per_second=None,step_seconds=None)
            optimizer.zero_grad(set_to_none=True);model.train();pending=0;total=0;tokens_total=0
            if epoch==first_epoch:total,tokens_total=resumed_totals
            loss_count=min(skipped*batch_size,train_samples) if samplewise_loss else tokens_total
            if benchmark:
                last_step=time.perf_counter();last_paused=report.paused
            else:
                training_progress=BatchProgress(report.paused)
            if restored_extra:
                if restored_extra[0] is not None:random.setstate(restored_extra[0])
                if restored_extra[1] is not None:np.random.set_state(restored_extra[1])
                restored_extra=None
            if restored_rng:
                torch.set_rng_state(restored_rng[0]);torch.cuda.set_rng_state(restored_rng[1]);restored_rng=None
            input_wait=0.
            for index,batch in enumerate(training,start=skipped):
                if benchmark and index-skipped>=warmup_batches:input_wait+=time.perf_counter()-last_step
                if not pending:
                    report.control()
                    if config['hours'] and time.time()-report.started-report.paused >= config['hours'] * 3600:
                        raise StopJob('已达到训练时限')
                target=batch.pop('target')
                tokens=int(target.ne(0).sum())
                previous_padding=batch.pop('previous_padding',None)
                if previous_padding is None:previous_padding=target.eq(0)
                if fast_training and hasattr(model,'training_causal_padding'):
                    previous_padding=model.training_causal_padding(batch['previous'],previous_padding,target)
                target=target.cuda(non_blocking=True)
                if previous_padding is not None:previous_padding=previous_padding.cuda(non_blocking=True)
                batch.pop('target_prefix',None)
                quality_weights=batch.pop('quality_weights',None)
                plan_targets={k:batch.pop(k).cuda(non_blocking=True) for k in ('plan_target','rhythm_target','plan_valid','forbidden_tokens')}
                if 'hand_flow_weights' in batch:
                    plan_targets['hand_flow_weights']=batch.pop('hand_flow_weights').cuda(non_blocking=True)
                if 'hand_reach_pairs' in batch:
                    plan_targets['hand_reach_pairs']=batch.pop('hand_reach_pairs').cuda(non_blocking=True)
                if 'tempo_examples' in batch:
                    plan_targets['tempo_examples']=batch.pop('tempo_examples').cuda(non_blocking=True)
                if samplewise_loss:plan_targets['bar_lengths']=batch['bar_lengths'].tolist()
                if fast_training:
                    batch=training_inputs(batch,audio_padding_policy==DUAL_LENGTH_AWARE_AUDIO)
                else:
                    batch={k:({n:t.cuda(non_blocking=True) for n,t in v.items()} if isinstance(v,dict) else v.cuda(non_blocking=True)) for k,v in batch.items()}
                group=min(accum,training_batches-(index//accum)*accum)
                # Profile a warmup batch only. Profiling can synchronize or
                # change allocator behavior, so it must stay outside timing.
                batch_number=index-skipped+1
                profiling=benchmark and batch_number==warmup_batches
                profiler=(torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                           torch.profiler.ProfilerActivity.CUDA]) if profiling else nullcontext())
                ran_native_counterfactual=ran_mert_counterfactual=False
                with profiler as prof,torch.autocast('cuda',dtype=dtype,enabled=use_amp):
                    conditioning={}
                    mix=teacher_mix(epoch,teacher_decay_epochs) if learning_profile==ENHANCED_PROFILE else 0.
                    if learning_profile==ENHANCED_PROFILE:
                        conditioning=dict(plan_target=plan_targets['plan_target'],plan_valid=plan_targets['plan_valid'],plan_teacher_mix=mix)
                    predictions=forward(**batch,previous_padding=previous_padding,**conditioning)
                    if contextual:
                        plan_targets['section_roles']=batch['section_roles']
                        plan_targets['objective_version']=effective_objective
                        # Every fourth batch tests temporal audio alignment.
                        # Rotate only real bars within the same song; lengths,
                        # metadata, chart context and padding remain unchanged.
                        if uses_audio_objective(effective_objective):
                            plan_targets['bar_audio']=batch['bar_audio']
                        if uses_audio_objective(effective_objective) and index%4==0:
                            shifted,different=displaced_bar_audio(batch['bar_audio'],batch['bar_lengths'])
                            if different.any():
                                ran_native_counterfactual=True
                                altered=dict(batch,bar_audio=shifted)
                                inputs={k:v for k,v in altered.items() if k!='previous'}
                                fake_plan=(model.predict_native_probe(**inputs) if fast_training
                                           else model.encode_context(**inputs)[2])
                                plan_targets['counterfactual_plan']=fake_plan
                                plan_targets['counterfactual_different']=different
                        if mert_mode and index%8==4:
                            shifted,different=displaced_bar_audio(
                                batch['mert_bar'],batch['mert_bar_lengths'])
                            if different.any():
                                ran_mert_counterfactual=True
                                if samplewise_loss:
                                    fake_mert_plan = model.predict_mert_probe(
                                        batch['global_mert'], batch['global_mert_lengths'],
                                        shifted, batch['mert_bar_lengths'])
                                else:
                                    # Earlier runs consumed dropout RNG in the full encoder.
                                    altered=dict(batch,mert_bar=shifted)
                                    _,_,_,_,fake_mert_plan,_=model.encode_context(
                                        **{k:v for k,v in altered.items() if k!='previous'},
                                        return_mert_probe=True)
                                plan_targets['counterfactual_mert_plan']=fake_mert_plan
                                plan_targets['counterfactual_mert_different']=different
                    if quality_weights is not None and contextual:
                        plan_targets['quality_weights']=(quality_weights if samplewise_loss else
                                                         quality_weights.cuda(non_blocking=True))
                    if fast_training:plan_targets.update(batched=True,defer_metrics=True)
                    loss,loss_parts=musical_loss(predictions,target,**plan_targets)
                    if not fast_training and not torch.isfinite(loss): raise RuntimeError('Loss 非有限数')
                    if samplewise_loss:
                        windows=accumulation_window_count(index,batch_size,accum,train_samples)
                        update_loss=loss*(len(target)/windows)
                    else:
                        update_loss=loss/group
                    scaler.scale(update_loss).backward()
                if fast_training:
                    # Synchronize once, still before any parameter update.
                    loss_value=float(loss.detach())
                    if not math.isfinite(loss_value):raise RuntimeError('Loss 非有限数')
                if profiling:
                    kernel_names=[e.key for e in prof.key_averages() if any(s in e.key.lower() for s in ('flash','efficient_attention','cudnn_attention','scaled_dot'))]
                pending+=1
                did_step=False
                if pending==group or index+1==training_batches:
                    lr_factor=learning_rate_factor(
                        updates,total_updates,warmup_fraction=warmup_fraction,min_ratio=min_lr_ratio)
                    for parameter_group in optimizer.param_groups:
                        parameter_group['lr']=config['learning_rate']*lr_factor
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(),config['clip_grad_norm'],error_if_nonfinite=not scaler.is_enabled())
                    scale_before=scaler.get_scale() if scaler.is_enabled() else None
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);pending=0
                    did_step=scale_before is None or scaler.get_scale()>=scale_before
                    updates+=int(did_step)
                # Fetching the loss scalar waits for the training stream. A
                # device-wide synchronization would also stall unrelated work.
                count=len(target) if samplewise_loss else tokens
                tokens_total+=tokens;loss_count+=count;total+=(loss_value if fast_training else float(loss.detach()))*count
                next_batch=index+1
                if benchmark:
                    finished=time.perf_counter()
                    elapsed=max(.000001,finished-last_step-(report.paused-last_paused))
                    last_step=finished;last_paused=report.paused
                    if batch_number==warmup_batches:
                        torch.cuda.reset_peak_memory_stats()
                        last_step=time.perf_counter()
                    if batch_number>warmup_batches:
                        benchmark_steps.append(dict(seconds=elapsed,tokens=tokens,optimizer_update=did_step,
                            native_counterfactual=ran_native_counterfactual,mert_counterfactual=ran_mert_counterfactual))
                    if len(benchmark_steps)==measure_batches:
                        by_path={}
                        for name,native,mert in (('standard',False,False),('native',True,False),
                                                 ('mert',False,True),('native_and_mert',True,True)):
                            by_path[name]=benchmark_statistics([step for step in benchmark_steps
                                if step['native_counterfactual']==native and step['mert_counterfactual']==mert])
                        atomic(output/'benchmark.json',dict(hardware=hw,warmup_batches=warmup_batches,
                            measured=benchmark_statistics(benchmark_steps),by_path=by_path,kernels=kernel_names,
                            fast_training=fast_training,input_wait_seconds=input_wait,
                            steps_seconds=[step['seconds'] for step in benchmark_steps],
                            peak_memory_gb=torch.cuda.max_memory_allocated()/1024**3,
                            peak_reserved_memory_gb=torch.cuda.max_memory_reserved()/1024**3,
                            parameters=metadata['parameters'],architecture=checkpoint_schema,
                            objective_version=effective_objective,batch_size=config['batch_size'],
                            gradient_accumulation=accum,num_workers=workers,compiled=bool(config.get('compile')),
                            note='Wall time includes batch waits, transfers, forward/backward and optimizer updates. '
                                 'Warmup, profiling, and checkpoints are excluded.'))
                        report.update(batch=next_batch,updates=updates,benchmark_file=str(output/'benchmark.json'))
                        return
                    continue
                timing=training_progress.advance(next_batch,training_batches,report.paused,tokens)
                if timing is not None:
                    if callable(loss_parts):loss_parts=loss_parts()
                    report.update(state='running',stage='train',epoch=epoch,epochs=epochs,batch=next_batch,batches=training_batches,
                        loss=total/max(loss_count,1),loss_parts=loss_parts,lr=optimizer.param_groups[0]['lr'],
                        learning_rate=optimizer.param_groups[0]['lr'],lr_factor=lr_factor,lr_schedule='warmup-cosine-v1',
                        updates=updates,**timing,
                        gpu_memory_gb=torch.cuda.max_memory_allocated()/1024**3,parameters=metadata['parameters'],
                        **({'plan_teacher_mix':mix} if learning_profile==ENHANCED_PROFILE else {}))
                if not pending and did_step and next_batch<training_batches and updates%100==0: save(epoch,next_batch)
            next_batch=training_batches
            if contextual:
                epoch_checkpoint=save(epoch+1,0,pending_validation=dict(
                    epoch=epoch,batches=training_batches,loss_sum=total,tokens=tokens_total))
            validate_start=time.perf_counter()-report.paused
            fit_seconds=max(0.,validate_start-epoch_start-snapshot_seconds)
            model.eval();vtotal=vcount=vtoken=vplan=vconfiguration=0
            vrhythm=vmert_rhythm=vmert_plan=0.
            val_hand_reach_sum=val_hand_reach_windows=0
            val_hand_reach_pairs=val_hand_reach_wins=0
            val_tempo_sum=val_tempo_windows=0
            audio_gain_total=audio_gain_count=0;chorus_error_total=chorus_count=0
            diversity_profiles=[];diversity_seen=set()
            validation_batches=len(validation_loader)
            report.update(stage='validation',batch=0,batches=validation_batches,validation_eta_seconds=None)
            validation_progress=BatchProgress(report.paused)
            with torch.inference_mode():
                for index,batch in enumerate(validation_loader):
                    report.control()
                    if config['hours'] and time.time()-report.started-report.paused >= config['hours'] * 3600:
                        raise StopJob('已达到训练时限')
                    target=batch.pop('target').cuda(non_blocking=True)
                    previous_padding=batch.pop('previous_padding',target.eq(0)).cuda(non_blocking=True)
                    batch.pop('target_prefix',None)
                    batch.pop('quality_weights',None)
                    plan_targets={k:batch.pop(k).cuda(non_blocking=True) for k in ('plan_target','rhythm_target','plan_valid','forbidden_tokens')}
                    if 'hand_flow_weights' in batch:
                        plan_targets['hand_flow_weights']=batch.pop('hand_flow_weights').cuda(non_blocking=True)
                    if 'hand_reach_pairs' in batch:
                        pairs=batch.pop('hand_reach_pairs')
                        val_hand_reach_windows+=int(pairs[...,2].gt(0).any(1).sum())
                        val_hand_reach_pairs+=int(pairs[...,2].gt(0).sum())
                        plan_targets['hand_reach_pairs']=pairs.cuda(non_blocking=True)
                    if 'tempo_examples' in batch:
                        marks=batch.pop('tempo_examples')
                        val_tempo_windows+=int(marks[...,2].gt(0).any(1).sum())
                        plan_targets['tempo_examples']=marks.cuda(non_blocking=True)
                    if samplewise_loss:plan_targets['bar_lengths']=batch['bar_lengths'].tolist()
                    batch={k:({n:t.cuda(non_blocking=True) for n,t in v.items()} if isinstance(v,dict) else v.cuda(non_blocking=True)) for k,v in batch.items()}
                    with torch.autocast('cuda',dtype=dtype,enabled=use_amp):
                        predictions=forward(**batch,previous_padding=previous_padding)
                        if 'hand_reach_pairs' in plan_targets:
                            positions,alternatives,distances=plan_targets['hand_reach_pairs'].unbind(-1)
                            rows=torch.arange(len(target),device=target.device)[:,None]
                            logits=predictions['token']
                            chosen=logits[rows,positions,target[rows,positions]]
                            other=logits[rows,positions,alternatives]
                            val_hand_reach_wins+=int(((chosen>other)&distances.gt(0)).sum())
                        if contextual:
                            plan_targets['section_roles']=batch['section_roles']
                            plan_targets['objective_version']=effective_objective
                            if uses_audio_objective(effective_objective):plan_targets['bar_audio']=batch['bar_audio']
                        if fast_training:plan_targets['batched']=True
                        loss,validation_parts=musical_loss(predictions,target,**plan_targets)
                        if not torch.isfinite(loss):
                            raise ValueError('验证损失非有限，已保留待验证检查点')
                        if contextual:
                            from context_training_loss import semantic_role_delta_error
                            role_error,role_count=semantic_role_delta_error(predictions['plan'],plan_targets['plan_target'],
                                batch['section_roles'],plan_targets['plan_valid'])
                            chorus_error_total+=float(role_error);chorus_count+=role_count
                            for local,record in enumerate(val_data.records[index*config['batch_size']:(index+1)*config['batch_size']]):
                                if not all(key in record for key in ('audio_sha256','chart_type','difficulty','level')):continue
                                group=(record['chart_type'],record['difficulty'],round(record['level']*2)/2)
                                identity=(group,record['audio_sha256'])
                                if identity in diversity_seen:continue
                                mask=plan_targets['plan_valid'][local].bool()
                                if not mask.any():continue
                                diversity_seen.add(identity)
                                diversity_profiles.append((group,record['audio_sha256'],
                                    predictions['plan'][local][mask].float().mean(0).cpu(),
                                    plan_targets['plan_target'][local][mask].float().mean(0).cpu()))
                        if contextual and uses_audio_objective(effective_objective) and index<8:
                            shifted,different=displaced_bar_audio(batch['bar_audio'],batch['bar_lengths'])
                            if different.any():
                                altered=dict(batch,bar_audio=shifted)
                                probe_inputs={k:v for k,v in altered.items() if k!='previous'}
                                fake_plan=(model.predict_native_probe(**probe_inputs)
                                           if hasattr(model,'predict_native_probe')
                                           else model.encode_context(**probe_inputs)[2])
                                fields=(0,1,2,3,4,9,11)
                                valid=plan_targets['plan_valid'].bool() & different[:,None]
                                true_error=(predictions['plan'].float()[:,:,fields]-plan_targets['plan_target'].float()[:,:,fields]).abs().mean(-1)
                                fake_error=(fake_plan.float()[:,:,fields]-plan_targets['plan_target'].float()[:,:,fields]).abs().mean(-1)
                                audio_gain_total+=float((fake_error-true_error)[valid].sum())
                                audio_gain_count+=int(valid.sum())
                    count=len(target) if samplewise_loss else int(target.ne(0).sum())
                    vcount+=count;vtotal+=float(loss)*count
                    vtoken+=float(validation_parts.get('token',0.))*count
                    vplan+=float(validation_parts.get('plan',0.))*count
                    vrhythm+=float(validation_parts['rhythm'])*count
                    if mert_mode:
                        vmert_rhythm+=float(validation_parts['mert_rhythm_alignment'])*count
                        vmert_plan+=float(validation_parts['mert_chart_alignment'])*count
                    vconfiguration+=float(validation_parts.get('configuration_tokens',0.))*count
                    val_hand_reach_sum+=validation_parts.get('hand_reach',0.)*count
                    val_tempo_sum+=validation_parts.get('tempo_hand',0.)*count
                    timing=validation_progress.advance(index+1,validation_batches,report.paused)
                    if timing is not None:
                        report.update(stage='validation',batch=index+1,batches=validation_batches,
                                      validation_eta_seconds=timing['eta_seconds'])
            from context_training_loss import cross_song_plan_diversity
            diversity=cross_song_plan_diversity(diversity_profiles) if contextual else dict(ratio=None,pairs=0)
            validation_loss=vtotal/max(vcount,1)
            validation_token_loss=vtoken/max(vcount,1)
            validation_plan_loss=vplan/max(vcount,1)
            # Report the fused rhythm and MERT probes separately. They share
            # the plan loss denominator and do not alter checkpoint selection.
            head_metrics=dict(
                validation_rhythm_loss=vrhythm/vcount if vcount else None,
                validation_mert_rhythm_loss=vmert_rhythm/vcount if mert_mode and vcount else None,
                validation_mert_plan_loss=vmert_plan/vcount if mert_mode and vcount else None)
            validation_configuration_loss=vconfiguration/max(vcount,1)
            validation_hand_reach_loss=(val_hand_reach_sum/val_hand_reach_windows if val_hand_reach_windows else None)
            validation_tempo_loss=val_tempo_sum/val_tempo_windows if val_tempo_windows else None
            selection_score=(validation_token_loss+.10*validation_plan_loss
                             +.02*validation_configuration_loss)
            if validation_hand_reach_loss is not None:
                selection_score += .02 * validation_hand_reach_loss
            if validation_tempo_loss is not None:
                selection_score += .03 * validation_tempo_loss
            improved,best_score,bad_validation_epochs,early_stopped=validation_decision(
                selection_score,best_score,bad_validation_epochs,patience)
            if improved:
                best_epoch=epoch
                if contextual:
                    from checkpoint_store import mark_best
                    basis='validation_window_plan_composite' if samplewise_loss else 'validation_token_plan_composite'
                    if validation_hand_reach_loss is not None:
                        basis='validation_window_plan_and_hand_reach'
                    if validation_tempo_loss is not None:
                        basis='validation_window_plan_hand_reach_and_tempo'
                    mark_best(output,epoch_checkpoint,best_score,epoch,basis)
            if contextual:
                from checkpoint_store import finish_validation
                state=validation_state()
                if validation_tempo_loss is not None:
                    state['tempo_hand']=dict(windows=val_tempo_windows,loss=validation_tempo_loss)
                if validation_hand_reach_loss is not None:
                    state['hand_reach']=dict(pairs=val_hand_reach_pairs,wins=val_hand_reach_wins,
                                             windows=val_hand_reach_windows,loss=validation_hand_reach_loss)
                finish_validation(epoch_checkpoint,epoch,state)
            else:
                save(epoch+1,0)
            wall_seconds=max(0.,time.perf_counter()-report.paused-epoch_start)
            phase_timing=dict(fast_training=fast_training,resumed_batch=skipped,
                train_seconds=round(fit_seconds,3),checkpoint_seconds=round(snapshot_seconds,3),
                validation_seconds=round(max(0.,wall_seconds-fit_seconds-snapshot_seconds),3),
                epoch_seconds=round(wall_seconds,3))
            report.update(phase_timing=phase_timing,validation_loss=validation_loss,
                          validation_token_loss=validation_token_loss,
                          validation_plan_loss=validation_plan_loss,**head_metrics,
                          validation_configuration_loss=validation_configuration_loss,
                          validation_hand_reach_loss=validation_hand_reach_loss,
                          validation_tempo_loss=validation_tempo_loss,
                          selection_score=selection_score,best_validation_loss=best_score,best_epoch=best_epoch,
                          bad_validation_epochs=bad_validation_epochs,early_stopping_patience=patience,
                          chorus_delta_mae=(chorus_error_total/chorus_count if chorus_count else None),
                          audio_alignment_gain=(audio_gain_total/audio_gain_count if audio_gain_count else None),
                          cross_song_diversity_ratio=diversity['ratio'],cross_song_diversity_pairs=diversity['pairs'])
            with (output/'history.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(dict(epoch=epoch,phase_timing=phase_timing,train_loss=total/max(loss_count,1),loss_basis=loss_basis,
                    validation_loss=validation_loss,validation_token_loss=validation_token_loss,
                    validation_plan_loss=validation_plan_loss,**head_metrics,
                    validation_configuration_loss=validation_configuration_loss,
                    validation_hand_reach_loss=validation_hand_reach_loss,
                    validation_tempo_loss=validation_tempo_loss,
                    selection_score=selection_score,best_validation_loss=best_score,best_epoch=best_epoch,
                    bad_validation_epochs=bad_validation_epochs,early_stopped=early_stopped,
                    chorus_delta_mae=(chorus_error_total/chorus_count if chorus_count else None),
                    audio_alignment_gain=(audio_gain_total/audio_gain_count if audio_gain_count else None),
                    cross_song_diversity_ratio=diversity['ratio'],cross_song_diversity_pairs=diversity['pairs']))+'\n')
            next_batch=0
            if early_stopped:
                report.update(state='running',stage='early_stopping',message=(
                    f'验证指标连续 {patience} 轮未改善；保留第 {best_epoch} 轮最佳检查点'),updates=updates)
                print(f'early stopping after {patience} stale validation epochs; best epoch {best_epoch}',flush=True)
                break
    except StopJob:
        # Controls are checked only at optimizer boundaries: no partial gradients lost.
        if not benchmark and updates > initial_updates and epoch_checkpoint is None:
            save(epoch,next_batch)
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args()
    job=json.loads(a.job.read_text(encoding='utf-8'));output=a.job.parent;report=Reporter(output)
    report.update(state='running',stage='starting')
    try:
        if job['mode'] in ('cache','both'):
            from train_syntax_v3 import build_cache
            architecture=str(job['config'].get('architecture',''))
            mert=architecture.startswith('mct-context-event-transformer-0.6')
            multiscale=architecture.startswith(('mct-context-event-transformer-0.4.3',
                                                'mct-context-event-transformer-0.6'))
            audit = job['config'].get('catalog_audit')
            sections = json.loads(Path(audit).read_text(encoding='utf-8')).get('section_annotations', {}) if audit else None
            build_cache(Path(job['config']['source']),Path(job['cache']),max_tokens=job['config']['max_tokens'],
                        window_seconds=job['config']['window_seconds'],multiscale_audio=multiscale,
                        mert_audio=mert,mert_device=job['config'].get('mert_device','auto'),
                        mert_model=job['config'].get('mert_model'),
                        section_annotations=sections,
                        progress=lambda d:report.update(**d),control=report.control)
        if job['mode'] in ('train','both','benchmark'):
            train(job['config'],Path(job['cache']),output,report,job['mode']=='benchmark')
        report.update(state='completed',stage='completed')
    except StopJob as exc:
        report.update(state='stopped', **({'message': str(exc)} if str(exc) else {}))
    except Exception as exc:
        report.update(state='failed',error=f'{type(exc).__name__}: {exc}')
        raise

if __name__=='__main__': main()
