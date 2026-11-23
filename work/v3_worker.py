"""GUI-managed v3 cache/training worker; cooperative controls and atomic state."""
import argparse, json, time, os, random, importlib.util, tempfile
import utf8_runtime
from pathlib import Path
from contextlib import nullcontext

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
    def update(self,**data):
        self.last.update(data);self.last.update(updated=time.time(),elapsed_seconds=time.time()-self.started-self.paused)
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
        paused_at=None
        while True:
            try: action=json.loads((self.output/'control.json').read_text(encoding='utf-8'))['action']
            except (OSError,ValueError,KeyError): action='run'
            if action=='stop': raise StopJob()
            if action!='pause':
                if paused_at:
                    self.paused+=time.time()-paused_at;self.update(state='running')
                return
            if paused_at is None: paused_at=time.time()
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

def train(config,cache,output,report,benchmark=False):
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from dataclasses import asdict
    from train_syntax_v3 import SyntaxDataset,collate,SyntaxTransformer,ModelConfig
    from musical_model import MusicalChartTransformer,musical_loss
    from chart_schema_v3 import SCHEMA,ALPHABET
    from context_transformer_v4 import ContextChartTransformer,ContextChartTransformer043
    architecture=config.get('architecture')
    contextual=architecture in (ContextChartTransformer.architecture,ContextChartTransformer043.architecture)
    multiscale=architecture==ContextChartTransformer043.architecture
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
    reference_policy='verified-only-v1'
    from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE,validate_profile,teacher_mix,initialize_weights
    learning_profile=validate_profile(config.get('learning_profile') or BASE_PROFILE)
    from audio_padding_v4 import LEGACY_AUDIO,LENGTH_AWARE_AUDIO,validate_audio_policy
    audio_padding_policy=validate_audio_policy(config.get('audio_padding_policy',LENGTH_AWARE_AUDIO)) if contextual else LEGACY_AUDIO
    from plan_context_policy import LEGACY_PLAN_CONTEXT,AUDIO_PLAN_CONTEXT,validate_plan_context
    plan_context_policy=validate_plan_context(config.get('plan_context_policy',AUDIO_PLAN_CONTEXT)) if contextual else LEGACY_PLAN_CONTEXT
    from chart_geometry_v4 import GEOMETRY_POLICY,LEGACY_GEOMETRY
    geometry_policy=config.get('geometry_policy',GEOMETRY_POLICY) if contextual else LEGACY_GEOMETRY
    if contextual:
        from reference_context_v4 import REFERENCE_POLICY, LEGACY_POLICY
        reference_policy=config.get('reference_policy',REFERENCE_POLICY)
        if config.get('resume'):
            # Old exact resumes retain their original reference inputs.
            from checkpoint_store import read as read_sidecar
            reference_policy=read_sidecar(Path(config['resume']).with_suffix('.json')).get('reference_policy',LEGACY_POLICY)
            learning_profile=validate_profile(read_sidecar(Path(config['resume']).with_suffix('.json')).get('learning_profile') or BASE_PROFILE)
            audio_padding_policy=validate_audio_policy(read_sidecar(Path(config['resume']).with_suffix('.json')).get('audio_padding_policy') or LEGACY_AUDIO)
            plan_context_policy=validate_plan_context(read_sidecar(Path(config['resume']).with_suffix('.json')).get('plan_context_policy') or LEGACY_PLAN_CONTEXT)
            geometry_policy=read_sidecar(Path(config['resume']).with_suffix('.json')).get('geometry_policy') or LEGACY_GEOMETRY
    if contextual:
        from context_dataset_v4 import ContextDataset, SongInterleaveSampler, collate
        from context_training_loss import context_loss as musical_loss, displaced_bar_audio
        from context_objective_version import OBJECTIVE_VERSION, LEGACY_OBJECTIVE_VERSION,SUPPORTED_OBJECTIVES,uses_audio_objective
        from musical_structure import MULTISCALE_AUDIO_SCHEMA
        bar_schema=MULTISCALE_AUDIO_SCHEMA if multiscale else 'bar-mean80-v1'
        train_data=ContextDataset(cache,'train',config['catalog_audit'],bar_schema,reference_policy,learning_profile,geometry_policy)
        val_data=ContextDataset(cache,'validation',config['catalog_audit'],bar_schema,reference_policy,learning_profile)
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
    model_config=ModelConfig()
    if contextual:
        model=(ContextChartTransformer043 if multiscale else ContextChartTransformer)(model_config,learning_profile,audio_padding_policy,plan_context_policy).cuda()
    else:
        model=MusicalChartTransformer(model_config).cuda()
    if config.get('init_checkpoint'):
        source_weights=torch.load(config['init_checkpoint'],map_location='cpu',weights_only=False)
        if source_weights.get('schema')!=checkpoint_schema or source_weights.get('alphabet')!=ALPHABET:
            raise ValueError('后训练初始检查点架构或词表不兼容')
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
                  config=config,parameters=sum(p.numel() for p in model.parameters()),
                  initialized_from=config.get('init_checkpoint'))
    effective_objective=OBJECTIVE_VERSION if contextual else None
    if contextual:
        metadata['objective_version']=effective_objective
        metadata['sampling_policy']=sampling_policy
        metadata['reference_policy']=reference_policy
        metadata['learning_profile']=learning_profile
        metadata['audio_padding_policy']=audio_padding_policy
        metadata['plan_context_policy']=plan_context_policy
        metadata['geometry_policy']=geometry_policy
        metadata['sustain_active_windows']=getattr(train_data,'sustain_active_windows',0)
        metadata['sustain_truncated_actions']=getattr(train_data,'sustain_truncated_actions',0)
    first_epoch=1;skip_batches=0;updates=0;restored_rng=None;resumed_totals=(0,0);restored_extra=None
    teacher_decay_epochs=config['epochs']
    if config.get('resume'):
        checkpoint=torch.load(config['resume'],map_location='cpu',weights_only=False)
        if checkpoint.get('schema')!=checkpoint_schema or checkpoint.get('alphabet')!=ALPHABET:
            raise ValueError('不能续训 v2 或不兼容的检查点')
        if contextual:
            if (checkpoint.get('audio_padding_policy') or LEGACY_AUDIO)!=audio_padding_policy:
                raise ValueError('检查点与旁车文件音频策略不匹配，拒绝改变续训行为')
            if (checkpoint.get('plan_context_policy') or LEGACY_PLAN_CONTEXT)!=plan_context_policy:
                raise ValueError('检查点与旁车文件规划通路不匹配，拒绝改变续训行为')
            if (checkpoint.get('geometry_policy') or LEGACY_GEOMETRY)!=geometry_policy:
                raise ValueError('检查点与旁车 D8 策略不匹配')
            effective_objective=checkpoint.get('objective_version') or LEGACY_OBJECTIVE_VERSION
            if effective_objective not in SUPPORTED_OBJECTIVES:
                raise ValueError('检查点训练目标未知，拒绝混合续训')
            sampling_policy=checkpoint.get('sampling_policy',legacy_sampling)
            if sampling_policy not in (legacy_sampling,fresh_sampling):
                raise ValueError('检查点采样策略未知，拒绝改变续训批次顺序')
            metadata['objective_version']=effective_objective
            metadata['sampling_policy']=sampling_policy
        if contextual and checkpoint.get('catalog_sha256')!=catalog_digest:
            raise ValueError('续训定数/类型核对快照已变化，请使用原快照')
        if checkpoint.get('cache')!=str(cache.resolve()): raise ValueError('续训必须使用相同缓存')
        if checkpoint.get('training_layout')!=[config['batch_size'],config['gradient_accumulation']]:
            raise ValueError('批次内续训必须保持 Batch 和梯度累积不变')
        model.load_state_dict(checkpoint['model']);optimizer.load_state_dict(checkpoint['optimizer'])
        for group in optimizer.param_groups:
            group['lr']=config['learning_rate'];group['weight_decay']=config['weight_decay']
        scaler.load_state_dict(checkpoint.get('scaler',{}))
        first_epoch=checkpoint['next_epoch'];skip_batches=checkpoint['next_batch'];updates=checkpoint['updates']
        teacher_decay_epochs=checkpoint.get('teacher_decay_epochs',config['epochs'])
        if first_epoch > config['epochs']:
            raise ValueError('检查点已完成所填总轮数，请增加总轮数后续训；不会从头重训')
        restored_rng=(checkpoint['rng_cpu'],checkpoint['rng_cuda'])
        restored_extra=(checkpoint.get('rng_python'),checkpoint.get('rng_numpy'))
        resumed_totals=(checkpoint.get('train_loss_sum',0),checkpoint.get('train_tokens',0))
    if contextual and config.get('objective_version',effective_objective)!=effective_objective:
        raise ValueError('任务记录与当前训练目标不一致，请从训练工作台重新启动')
    if contextual and effective_objective==OBJECTIVE_VERSION:
        report.update(stage='load_features',message='正在标注相邻切片的实际落点衔接')
        for dataset in (train_data,val_data):
            dataset.prepare_hand_flow()
    atomic(output/'metadata.json',metadata)
    report.update(train_samples=len(train_data),validation_samples=len(val_data),device=hw['gpu'],
                  parameters=metadata['parameters'],architecture=checkpoint_schema,learning_profile=learning_profile,
                  objective_version=effective_objective,
                  sustain_active_windows=getattr(train_data,'sustain_active_windows',0))
    epochs=config['epochs'];accum=config['gradient_accumulation']
    # Compilation is optional; eager CUDA remains available on unsupported Windows setups.
    forward=model
    if config.get('compile'):
        if not hw['compile_available']: raise ValueError('未安装可用 Triton，关闭 compile 后可用 CUDA/SDPA 训练')
        forward=torch.compile(model,dynamic=True)
    def save(next_epoch,next_batch):
        value=dict(schema=checkpoint_schema,alphabet=ALPHABET,model_config=asdict(model_config),cache=str(cache.resolve()),
                   catalog_audit=config.get('catalog_audit'),catalog_sha256=catalog_digest,generation_validated=False if contextual else None,
                   initialized_from=config.get('init_checkpoint'),
                   training_layout=[config['batch_size'],config['gradient_accumulation']],
                   model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                   next_epoch=next_epoch,next_batch=next_batch,updates=updates,
                   train_loss_sum=total if next_batch else 0,train_tokens=tokens_total if next_batch else 0,
                   rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state(),
                   rng_python=random.getstate(),rng_numpy=np.random.get_state())
        if contextual:
            value['objective_version']=effective_objective
            value['sampling_policy']=sampling_policy
            value['reference_policy']=reference_policy
            value['learning_profile']=learning_profile
            value['audio_padding_policy']=audio_padding_policy
            value['plan_context_policy']=plan_context_policy
            value['geometry_policy']=geometry_policy
            value['plan_context_updates']=updates if plan_context_policy==AUDIO_PLAN_CONTEXT else 0
            value['enhanced_updates']=updates if learning_profile==ENHANCED_PROFILE else 0
            value['sustain_active_windows']=getattr(train_data,'sustain_active_windows',0)
            value['teacher_decay_epochs']=teacher_decay_epochs
            from checkpoint_store import save as save_snapshot
            saved=save_snapshot(value,output)
            report.update(checkpoint=str(saved),saved_updates=updates,checkpoint_saved_at=time.time())
        else:
            temp=output/'latest.tmp.pt';torch.save(value,temp);temp.replace(output/'latest.pt')
    workers=config['num_workers']
    def loader(data,epoch,shuffle,skip=0):
        generator=torch.Generator().manual_seed(seed+epoch)
        layout=dict(batch_size=config['batch_size'],shuffle=shuffle)
        if contextual and shuffle:
            from torch.utils.data import WeightedRandomSampler,BatchSampler
            sampler=(SongInterleaveSampler(data.records,seed+epoch) if sampling_policy==fresh_sampling else
                     WeightedRandomSampler(data.sample_weights(),len(data),replacement=True,generator=generator))
            batches=BatchSampler(sampler,config['batch_size'],False)
            if skip:
                from resume_sampler import SkipBatches
                batches=SkipBatches(batches,skip)
            layout=dict(batch_sampler=batches)
        elif skip:
            from torch.utils.data import RandomSampler,BatchSampler
            from resume_sampler import SkipBatches
            layout=dict(batch_sampler=SkipBatches(BatchSampler(RandomSampler(data,generator=generator),config['batch_size'],False),skip))
        return DataLoader(data,**layout,collate_fn=collate,
            num_workers=workers,pin_memory=True,persistent_workers=workers>0,
            **({'prefetch_factor':2} if workers else {}),generator=generator)
    epoch=first_epoch;next_batch=skip_batches;pending=0
    steps_measured=[];kernel_names=[]
    # Training budget excludes cache construction and model initialization.
    report.started=time.time();report.paused=0
    report.update(stage='train',elapsed_seconds=0)
    if contextual:report.update(audio_padding_policy=audio_padding_policy)
    if contextual:report.update(plan_context_policy=plan_context_policy)
    if contextual and not config.get('resume') and not config.get('init_checkpoint') and config['learning_rate']<=2e-5:
        warning='当前是从零训练，学习率不高于 2e-5；这不是后训练。若想接已有模型学习，请选择后训练及初始检查点。'
        report.update(training_warning=warning)
        print('WARNING: '+warning,flush=True)
    try:
        for epoch in range(first_epoch,epochs+1):
            skipped=skip_batches if epoch==first_epoch else 0
            train_data.epoch=epoch
            training=loader(train_data,epoch,True,skipped)
            training_batches=len(training)+skipped
            optimizer.zero_grad(set_to_none=True);model.train();pending=0;total=0;tokens_total=0
            if epoch==first_epoch:total,tokens_total=resumed_totals
            last_step=time.perf_counter();last_paused=report.paused
            if restored_extra:
                if restored_extra[0] is not None:random.setstate(restored_extra[0])
                if restored_extra[1] is not None:np.random.set_state(restored_extra[1])
                restored_extra=None
            for index,batch in enumerate(training,start=skipped):
                if restored_rng:
                    torch.set_rng_state(restored_rng[0]);torch.cuda.set_rng_state(restored_rng[1]);restored_rng=None
                if not pending: report.control()
                if config['hours'] and report.last.get('elapsed_seconds',0)>=config['hours']*3600:
                    atomic(output/'control.json',{'action':'pause'})
                    config['hours']=0  # One-shot deadline; manual Continue must not re-pause forever.
                    if not pending: report.control()
                start=last_step
                target=batch.pop('target').cuda(non_blocking=True)
                quality_weights=batch.pop('quality_weights',None)
                plan_targets={k:batch.pop(k).cuda(non_blocking=True) for k in ('plan_target','rhythm_target','plan_valid','forbidden_tokens')}
                if 'hand_flow_weights' in batch:
                    plan_targets['hand_flow_weights']=batch.pop('hand_flow_weights').cuda(non_blocking=True)
                batch={k:({n:t.cuda(non_blocking=True) for n,t in v.items()} if isinstance(v,dict) else v.cuda(non_blocking=True)) for k,v in batch.items()}
                group=min(accum,training_batches-(index//accum)*accum)
                profiler=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) if benchmark and not steps_measured else nullcontext()
                with profiler as prof,torch.autocast('cuda',dtype=dtype,enabled=use_amp):
                    conditioning={}
                    mix=teacher_mix(epoch,teacher_decay_epochs) if learning_profile==ENHANCED_PROFILE else 0.
                    if learning_profile==ENHANCED_PROFILE:
                        conditioning=dict(plan_target=plan_targets['plan_target'],plan_valid=plan_targets['plan_valid'],plan_teacher_mix=mix)
                    predictions=forward(**batch,previous_padding=target.eq(0),**conditioning)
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
                                altered=dict(batch,bar_audio=shifted)
                                _,_,fake_plan,_=model.encode_context(**{k:v for k,v in altered.items() if k!='previous'})
                                plan_targets['counterfactual_plan']=fake_plan
                                plan_targets['counterfactual_different']=different
                    if quality_weights is not None and contextual:plan_targets['quality_weights']=quality_weights.cuda(non_blocking=True)
                    loss,loss_parts=musical_loss(predictions,target,**plan_targets)
                    if not torch.isfinite(loss): raise RuntimeError('Loss 非有限数')
                    scaler.scale(loss/group).backward()
                if benchmark and prof:
                    kernel_names=[e.key for e in prof.key_averages() if any(s in e.key.lower() for s in ('flash','efficient_attention','cudnn_attention','scaled_dot'))]
                pending+=1
                if pending==group or index+1==training_batches:
                    scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),config['clip_grad_norm'])
                    scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True);pending=0;updates+=1
                torch.cuda.synchronize()
                elapsed=max(.000001,time.perf_counter()-start-(report.paused-last_paused))
                steps_measured.append(elapsed)
                tokens=int(target.ne(0).sum());tokens_total+=tokens;total+=float(loss.detach())*tokens
                next_batch=index+1
                report.update(state='running',stage='train',epoch=epoch,epochs=epochs,batch=next_batch,batches=training_batches,
                    loss=total/tokens_total,loss_parts=loss_parts,lr=optimizer.param_groups[0]['lr'],learning_rate=optimizer.param_groups[0]['lr'],updates=updates,
                    tokens_per_second=tokens/elapsed,step_seconds=elapsed,
                    eta_seconds=(training_batches-next_batch)*sum(steps_measured[-20:])/min(20,len(steps_measured)),
                    gpu_memory_gb=torch.cuda.max_memory_allocated()/1024**3,parameters=metadata['parameters'])
                if learning_profile==ENHANCED_PROFILE:report.update(plan_teacher_mix=mix)
                last_step=time.perf_counter();last_paused=report.paused
                if benchmark and len(steps_measured)>=4:
                    atomic(output/'benchmark.json',dict(hardware=hw,steps_seconds=steps_measured,kernels=kernel_names,
                        peak_memory_gb=torch.cuda.max_memory_allocated()/1024**3,parameters=metadata['parameters'],
                        note='Full-size model, real audio windows, forward/backward; first step includes profiler overhead'))
                    return
                if not pending and updates%100==0: save(epoch,next_batch)
            next_batch=training_batches
            save(epoch,next_batch)
            model.eval();vtotal=vcount=0;audio_gain_total=audio_gain_count=0;chorus_error_total=chorus_count=0
            diversity_profiles=[];diversity_seen=set()
            validation_loader=loader(val_data,epoch,False)
            with torch.inference_mode():
                for index,batch in enumerate(validation_loader):
                    report.control()
                    target=batch.pop('target').cuda(non_blocking=True)
                    batch.pop('quality_weights',None)
                    plan_targets={k:batch.pop(k).cuda(non_blocking=True) for k in ('plan_target','rhythm_target','plan_valid','forbidden_tokens')}
                    if 'hand_flow_weights' in batch:
                        plan_targets['hand_flow_weights']=batch.pop('hand_flow_weights').cuda(non_blocking=True)
                    batch={k:({n:t.cuda(non_blocking=True) for n,t in v.items()} if isinstance(v,dict) else v.cuda(non_blocking=True)) for k,v in batch.items()}
                    with torch.autocast('cuda',dtype=dtype,enabled=use_amp):
                        predictions=forward(**batch,previous_padding=target.eq(0))
                        if contextual:
                            plan_targets['section_roles']=batch['section_roles']
                            plan_targets['objective_version']=effective_objective
                            if uses_audio_objective(effective_objective):plan_targets['bar_audio']=batch['bar_audio']
                        loss,_=musical_loss(predictions,target,**plan_targets)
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
                                _,_,fake_plan,_=model.encode_context(**{k:v for k,v in altered.items() if k!='previous'})
                                fields=(0,1,2,3,4,9,11)
                                valid=plan_targets['plan_valid'].bool() & different[:,None]
                                true_error=(predictions['plan'].float()[:,:,fields]-plan_targets['plan_target'].float()[:,:,fields]).abs().mean(-1)
                                fake_error=(fake_plan.float()[:,:,fields]-plan_targets['plan_target'].float()[:,:,fields]).abs().mean(-1)
                                audio_gain_total+=float((fake_error-true_error)[valid].sum())
                                audio_gain_count+=int(valid.sum())
                    count=int(target.ne(0).sum());vcount+=count;vtotal+=float(loss)*count
                    report.update(stage='validation',batch=index+1,batches=len(validation_loader))
            save(epoch+1,0)
            from context_training_loss import cross_song_plan_diversity
            diversity=cross_song_plan_diversity(diversity_profiles) if contextual else dict(ratio=None,pairs=0)
            report.update(validation_loss=vtotal/max(vcount,1),
                          chorus_delta_mae=(chorus_error_total/chorus_count if chorus_count else None),
                          audio_alignment_gain=(audio_gain_total/audio_gain_count if audio_gain_count else None),
                          cross_song_diversity_ratio=diversity['ratio'],cross_song_diversity_pairs=diversity['pairs'])
            with (output/'history.jsonl').open('a',encoding='utf-8') as log:
                log.write(json.dumps(dict(epoch=epoch,train_loss=total/max(tokens_total,1),validation_loss=vtotal/max(vcount,1),
                    chorus_delta_mae=(chorus_error_total/chorus_count if chorus_count else None),
                    audio_alignment_gain=(audio_gain_total/audio_gain_count if audio_gain_count else None),
                    cross_song_diversity_ratio=diversity['ratio'],cross_song_diversity_pairs=diversity['pairs']))+'\n')
            next_batch=0
    except StopJob:
        # Controls are checked only at optimizer boundaries: no partial gradients lost.
        save(epoch,next_batch)
        raise

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);a=p.parse_args()
    job=json.loads(a.job.read_text(encoding='utf-8'));output=a.job.parent;report=Reporter(output)
    report.update(state='running',stage='starting')
    try:
        if job['mode'] in ('cache','both'):
            from train_syntax_v3 import build_cache
            build_cache(Path(job['config']['source']),Path(job['cache']),max_tokens=job['config']['max_tokens'],
                        window_seconds=job['config']['window_seconds'],progress=lambda d:report.update(**d),control=report.control)
        if job['mode'] in ('train','both','benchmark'):
            train(job['config'],Path(job['cache']),output,report,job['mode']=='benchmark')
        report.update(state='completed',stage='completed')
    except StopJob:
        report.update(state='stopped')
    except Exception as exc:
        report.update(state='failed',error=f'{type(exc).__name__}: {exc}')
        raise

if __name__=='__main__': main()
