"""No torch on HTTP/UI path. V4 artifacts are never confused with V3 weights."""
import json
import math
import re
from collections import Counter
from pathlib import Path
import subprocess
import time
import zipfile
import psutil
from app_version import APP_NAME, VERSION

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output-mct-v4'
RECORD=BASE/'active.json'
SETTINGS=Path(__file__).with_name('mct_v4_config.json')
SCHEMA='mct-phrase-context-0.4.0'
RISK_POLICY='maimuri-rule-supervision-temporal-3'
SEMANTIC_ANALYZER='allin1-1.1.0-harmonix-fold0-mct-torch-na'
TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.3-multiscale'
LEGACY_TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.1-semantic'


def transformer_execution_settings(saved):
    """Use persisted event-model settings, never planner/test batch defaults."""
    return dict(batch_size=saved['batch_size'],gradient_accumulation=saved['gradient_accumulation'],
                num_workers=saved['num_workers'],compile=saved.get('compile',False))


def transformer_controls(saved,old):
    batch=saved.get('batch_size',old.get('batch_size',4))
    # Migrate historical planner batches shown in the V4 training form.
    if not isinstance(batch,int) or isinstance(batch,bool) or not 1<=batch<=8:
        batch=old.get('batch_size',4)
    return dict(batch_size=batch,gradient_accumulation=saved.get('gradient_accumulation',old.get('gradient_accumulation',8)),
                num_workers=saved.get('num_workers',old.get('num_workers',2)),compile=saved.get('compile',old.get('compile',False)))


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def atomic(path,value):
    from v3_worker import atomic as write_atomic
    write_atomic(Path(path),value)


def audit_training_source(source, catalog_dir):
    """Pin exact matches and separately label usable community charts.

    Local display levels are approximate. Missing SD/DX tags remain unknown;
    they are never represented as verified constants or guessed DX charts.
    """
    from chart_catalog import audit as build_audit
    snapshot_file=Path(catalog_dir)/'snapshot.json'
    if not snapshot_file.is_file():
        raise ValueError('定数目录缺少 snapshot.json，无法核对当前训练集')
    snapshot=json.loads(snapshot_file.read_text(encoding='utf-8'))
    report=build_audit(source,snapshot)
    if not report['charts']:
        raise ValueError('训练目录中没有可识别的谱面，未开始切片')
    weak=0
    for row in report['charts']:
        if row['status']=='verified':
            row['level_source']='verified_constant'
            continue
        # Ambiguous public matches must not be promoted to exact labels.
        # A chart with a readable local level can still teach audio, timing,
        # arrangement and note grammar without pretending its type is known.
        match=re.fullmatch(r'\s*(\d+(?:\.\d+)?)(\+?)\s*',row.get('local_display_level',''))
        if not match:continue
        level=float(match[1])+(.5 if match[2] else 0.)
        if not 1<=level<=15.9:continue
        from chart_catalog import local_identity
        _,hint=local_identity(row['title'],Path(row['chart']).parent.name)
        if hint=='conflict':continue
        row.update(status='weak',constant=level,chart_type=hint or 'unknown',
                   level_source='local_display_approximation',
                   chart_type_source='explicit_local_tag' if hint else 'unknown')
        weak+=1
    report['counts']=dict(Counter(row['status'] for row in report['charts']))
    report['label_policy']='verified-or-local-display-with-unknown-type-v1'
    if not report['counts'].get('verified',0) and not weak:
        raise ValueError('当前训练集没有可用谱面等级标签；未开始切片和训练')
    from quality_weights_v4 import apply_source_quality
    return apply_source_quality(report,source)


def process():
    rec=read(RECORD)
    try:
        p=psutil.Process(rec['pid'])
        if abs(p.create_time()-rec['created'])>.1:return None
        expected=str((ROOT/'work'/'mct_v4_worker.py').resolve()).casefold()
        # Manual launches may use work/mct_v4_worker.py. Match a real argv
        # path, not a substring in a shell/-c diagnostic command.
        candidates=[arg for arg in p.cmdline()[1:] if Path(arg).name=='mct_v4_worker.py']
        if not any(str((Path(p.cwd())/arg).resolve()).casefold()==expected for arg in candidates):return None
        return p
    except (KeyError,psutil.Error):return None


def artifacts(source=None,cache=None):
    banks=[];checkpoints=[]
    for file in BASE.glob('*/bank/manifest.json'):
        data=read(file)
        matches=all(expected is None or str(Path(data.get(key,'')).resolve()).casefold()==str(Path(expected).resolve()).casefold()
                    for key,expected in [('source',source),('cache',cache)])
        if matches and data.get('schema')==SCHEMA and data.get('bank_schema')==2 and data.get('complete') and not data.get('limited_build') and (file.parent/'phrases.sqlite').is_file():
            banks.append(file)
    for file in BASE.glob('*/ready.json'):
        data=read(file)
        checkpoint=Path(data.get('checkpoint',''))
        bank=Path(data.get('bank',''));manifest=read(bank/'manifest.json')
        if data.get('schema')==SCHEMA and data.get('trained') and data.get('quality_validated') and data.get('risk_policy')==RISK_POLICY and checkpoint.is_file() and zipfile.is_zipfile(checkpoint):
            if manifest.get('bank_schema')==2 and manifest.get('complete') and not manifest.get('limited_build',True) and (bank/'phrases.sqlite').is_file():checkpoints.append(file)
    bank=max(banks,key=lambda p:p.stat().st_mtime) if banks else None
    checkpoint=max(checkpoints,key=lambda p:p.stat().st_mtime) if checkpoints else None
    selected=read(checkpoint) if checkpoint else {}
    return str(bank.parent) if bank else selected.get('bank',''),selected


def status():
    bank,ready=artifacts();rec=read(RECORD);folder=Path(rec['folder']) if rec.get('folder') else None
    state=read(folder/'progress.json') if folder else {}
    result=read(folder/'result.json') if folder else {}
    if result:
        state={**state,**{k:v for k,v in result.items() if k!='stage'},'operation':result.get('stage')}
    active=process() is not None
    progress_age=max(0.,time.time()-state['updated']) if isinstance(state.get('updated'),(int,float)) else None
    progress_stalled=bool(active and state.get('state')=='running' and progress_age is not None and progress_age>120)
    if ready and not ready.get('parameters'):
        ready['parameters']=read(Path(ready['checkpoint']).parent/'result.json').get('result',{}).get('parameters')
    if not active and state.get('state') in ('running','paused'):state['state']='interrupted'
    log=''
    if folder:
        try:
            with (folder/'console.log').open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-8000));log=f.read().decode('utf-8',errors='replace')
        except OSError:pass
    evaluation=read(folder/'evaluation.json') if folder else {}
    from mct_v4_view import view
    from v4_overview import overview
    saved=read(SETTINGS);saved['audit_samples']=max(256,int(saved.get('audit_samples',256)))
    import v3_dashboard
    saved.update(transformer_controls(saved,v3_dashboard.status()['config']))
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    cache_state=semantic_cache_state(saved.get('cache',''),saved.get('source',''),MULTISCALE_AUDIO_SCHEMA)
    old_cache_state=semantic_cache_state(saved.get('cache',''),saved.get('source',''),'bar-mean80-v1')
    from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE
    from context_objective_version import OBJECTIVE_VERSION, SUPPORTED_OBJECTIVES
    objective = state.get('objective_version')
    if folder and not objective:
        objective = read(folder/'metadata.json').get('objective_version')
    if folder and active and not objective:
        objective = read(folder/'config.json').get('objective_version')
    if objective in SUPPORTED_OBJECTIVES:
        state['training_version'] = objective.split('-')[1]
    return dict(app_name=APP_NAME,version=VERSION,pipeline_revision='hand-flow-v1',learning_profiles=[BASE_PROFILE,ENHANCED_PROFILE],active=active,progress=state,progress_age_seconds=progress_age,
                objective_version=OBJECTIVE_VERSION,
                progress_stalled=progress_stalled,bank=bank,checkpoint=ready.get('checkpoint'),
                view=view(state,evaluation),job_folder=str(folder) if folder else '',
                ready=ready,overview=overview(BASE),config=saved,log=log,
                evaluation=evaluation,transformer_checkpoints=transformer_checkpoints(),
                generation_checkpoints=transformer_checkpoints(),
                upgrade_cache_ready=old_cache_state['semantic_cache_ready'],
                upgrade_cache_reason=old_cache_state['cache_reason'],**cache_state)


def semantic_cache_state(cache,source='',expected_schema=None):
    """Explain cache readiness to the GUI instead of leaving a disabled button ambiguous."""
    if not cache:
        return dict(semantic_cache_ready=False,cache_reason='尚未选择多尺度语义缓存')
    root=Path(cache)
    schema=read(root/'schema.json')
    if not schema:
        return dict(semantic_cache_ready=False,cache_reason='缓存目录没有 schema.json')
    if not schema.get('complete'):
        return dict(semantic_cache_ready=False,cache_reason='切片尚未完整完成')
    if schema.get('semantic_structure')!=SEMANTIC_ANALYZER:
        return dict(semantic_cache_ready=False,cache_reason='这是旧版缓存，没有主歌/副歌语义标签')
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    required=expected_schema or 'bar-mean80-v1'
    if schema.get('bar_audio_schema','bar-mean80-v1')!=required:
        return dict(semantic_cache_ready=False,cache_reason='小节音频特征版本不匹配：当前模型需多尺度缓存；旧检查点可按原缓存续训')
    if source and str(Path(schema.get('source','')).resolve()).casefold()!=str(Path(source).resolve()).casefold():
        return dict(semantic_cache_ready=False,cache_reason='缓存来源与当前训练集不一致')
    if not (root/'index.jsonl').is_file():
        return dict(semantic_cache_ready=False,cache_reason='缓存缺少事件索引 index.jsonl')
    return dict(semantic_cache_ready=True,cache_reason='多尺度语义缓存校验通过' if required==MULTISCALE_AUDIO_SCHEMA else '旧版检查点原缓存校验通过')


def transformer_checkpoints(certified_only=False):
    from checkpoint_store import records
    from context_objective_version import SUPPORTED_OBJECTIVES
    from generation_permits import load_checkpoint_permit
    items=[]
    for folder in BASE.iterdir():
        if not folder.is_dir():continue
        for item in records(folder):
            if item.get('schema') not in (TRANSFORMER_SCHEMA,LEGACY_TRANSFORMER_SCHEMA):continue
            permit=load_checkpoint_permit(item['path'])
            if certified_only and not permit:continue
            item['generation_permit']=permit or None
            item['capabilities']=(permit.get('capabilities',[]) if permit else
                [f'{kind}:{mode}:d{difficulty}' for kind in ('standard','dx')
                 for mode in ('audio','fit') for difficulty in range(1,8)])
            state='已预认证' if permit else '生成时严格验收'
            objective=item.get('objective_version')
            version=objective.split('-')[1] if objective in SUPPORTED_OBJECTIVES else (
                '0.4.3' if item['schema']==TRANSFORMER_SCHEMA else '0.4.1 旧权重')
            mechanism='强化规划/长音' if item.get('learning_profile')=='plan-sustain-v1' else '基础机制'
            item['label']=f"{version} · {mechanism} · {folder.name} · 第 {item['next_epoch']} 轮 / Batch {item['next_batch']} · {item['updates']} 次更新 · {state}"
            items.append(item)
    return sorted(items,key=lambda x:(x['updates'],x.get('saved_at',0)),reverse=True)


def select_finetune_checkpoint(candidates,requested='',source=None):
    if requested:
        wanted=str(Path(requested).resolve()).casefold()
        return next((item for item in candidates if str(Path(item['path']).resolve()).casefold()==wanted),None)
    # Updates restart at zero on finetune. Sorting by updates alone hides a
    # completed adaptation behind its older pretraining checkpoint.
    completed=[]
    for item in candidates:
        folder=Path(item['path']).parent
        config=read(folder/'config.json');result=read(folder/'result.json')
        same_source=not source or str(Path(config.get('source','')).resolve()).casefold()==str(Path(source).resolve()).casefold()
        if same_source and config.get('init_checkpoint') and result.get('state')=='complete':
            completed.append(item)
    if completed:return max(completed,key=lambda item:item.get('saved_at',0))
    return candidates[0] if candidates else None


def action(name,data):
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    p=process();rec=read(RECORD)
    if name in ('pause','resume','stop'):
        if not p:raise ValueError('没有运行中的 MCT 任务')
        atomic(Path(rec['folder'])/'control.json',dict(action={'pause':'pause','resume':'run','stop':'stop'}[name]))
        return dict(ok=True,message='请求已提交，在安全步骤边界生效')
    if p:raise ValueError('MCT 任务已在运行，不能重复启动或修改参数')
    if name not in ('build','train','both','save','transformer','transformer-both','transformer-upgrade','transformer-resume','transformer-finetune'):raise ValueError('未知 MCT 操作')
    data=dict(data)
    selected=None
    init_checkpoint=None
    if name=='transformer-finetune':
        requested=str(data.pop('checkpoint','')).strip()
        candidates=[item for item in transformer_checkpoints() if item['schema']==TRANSFORMER_SCHEMA]
        init_checkpoint=select_finetune_checkpoint(candidates,requested,data.get('source') or read(SETTINGS).get('source'))
        if not init_checkpoint:raise ValueError('后训练需要选择兼容的多尺度 Transformer 检查点')
    if name=='transformer-resume':
        requested=str(Path(data.pop('checkpoint','')).resolve()).casefold()
        selected=next((item for item in transformer_checkpoints() if item['path'].casefold()==requested),None)
        if not selected:raise ValueError('请选择完整的 Transformer 检查点；不会回退到从头训练')
        from context_objective_version import SUPPORTED_OBJECTIVES
        if selected.get('objective_version') not in (*SUPPORTED_OBJECTIVES,None):
            raise ValueError('未知检查点训练目标，不能续训')
    import v3_dashboard
    old=v3_dashboard.status()['config']
    config={'source':old['source'],'cache':old['cache'],'epochs':15,'batch_size':512,
            'learning_rate':.0003,'audit_samples':256,'hours':8,'weight_decay':.01,'grad_clip':1.,**read(SETTINGS)}
    config.update(transformer_controls(config,old))
    config.pop('init_checkpoint',None);config.pop('resume',None)
    config['audit_samples']=max(256,int(config.get('audit_samples',256)))
    ranges={'epochs':(int,1,100),'batch_size':(int,1,8),'gradient_accumulation':(int,1,64),'num_workers':(int,0,8),'learning_rate':(float,1e-6,.01),
            'hours':(float,0,72),'audit_samples':(int,256,4096),'weight_decay':(float,0,1),'grad_clip':(float,.01,100)}
    for key,value in data.items():
        if key in ranges:
            kind,lo,hi=ranges[key];num=kind(value)
            if not math.isfinite(num) or not lo<=num<=hi or isinstance(value,bool):raise ValueError('参数无效：'+key)
            if kind is int and float(value)!=num:raise ValueError('参数必须为整数：'+key)
            config[key]=num
        elif key=='cache' and name=='transformer-both':
            # This operation always allocates a fresh cache. The currently
            # displayed legacy cache is informational and must not block it.
            continue
        elif key in ('source','cache'):
            if not str(value).strip():
                if key=='cache':
                    config[key]=''
                    continue
                raise ValueError('请选择官谱目录，不能把项目根目录当作数据源')
            path=Path(value).resolve()
            if not path.is_dir():raise ValueError('目录不存在：'+key)
            config[key]=str(path)
        elif key=='learning_profile':
            from learning_profile_v4 import validate_profile
            config[key]=validate_profile(value)
        else:raise ValueError('未知参数：'+key)
    if name=='save':
        atomic(SETTINGS,config);return dict(ok=True,message='已保存 MCT 参数，下一次启动生效')
    if name in ('transformer','transformer-both','transformer-upgrade','transformer-resume','transformer-finetune'):
        from context_objective_version import LEGACY_OBJECTIVE_VERSION, OBJECTIVE_VERSION
        audits=sorted(BASE.glob('catalog-*/audit.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not audits:raise ValueError('缺少标准/DX 与真实定数核对报告，不能启动 Transformer')
        audit=audits[0]
        source_audit=None
        if selected:
            if str(Path(config['cache']).resolve()).casefold()!=str(Path(selected['cache']).resolve()).casefold():
                raise ValueError('续训必须选择该检查点原有缓存，无需重新切片')
            audit=Path(selected['catalog_audit'])
            if not audit.is_file():raise ValueError('续训所需原定数核对快照缺失')
            if config['epochs']<selected['next_epoch']:raise ValueError('所填总轮数已完成，请增加总轮数')
        else:
            source_audit=audit_training_source(config['source'],audit.parent)
        stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
        folder=BASE/stamp;folder.mkdir(parents=True)
        if source_audit is not None:
            audit=folder/'source-audit.json'
            atomic(audit,source_audit)
        previous_cache=config.get('cache','')
        if name=='transformer-upgrade':
            state=semantic_cache_state(config.get('cache',''),config.get('source',''),'bar-mean80-v1')
            if not state['semantic_cache_ready']:raise ValueError(state['cache_reason']+'；请选择完整的旧语义缓存')
            config['upgrade_from']=str(Path(config['cache']).resolve())
            config['cache']=str((ROOT/'cache-syntax-v3'/(stamp+'-mct051-upgraded')).resolve())
        elif name=='transformer-both':
            # A new directory is mandatory: an old/incomplete cache is never overwritten.
            config['cache']=str((ROOT/'cache-syntax-v3'/(stamp+'-mct051')).resolve())
        else:
            expected='bar-mean80-v1' if selected and selected['schema']==LEGACY_TRANSFORMER_SCHEMA else None
            state=semantic_cache_state(config.get('cache',''),config.get('source',''),expected or MULTISCALE_AUDIO_SCHEMA)
            if not state['semantic_cache_ready']:raise ValueError(state['cache_reason']+'；请点“语义重切片并训练”')
        # Planner Batch=512 is never reused for a 38M event Transformer.
        # Keep the last usable cache selected until the new cache is complete.
        # A failed/stopped upgrade must not strand the GUI on a partial path.
        if init_checkpoint:config['learning_rate']=min(config['learning_rate'],2e-5)
        from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE,validate_profile
        if selected:config['learning_profile']=selected.get('learning_profile') or BASE_PROFILE
        elif init_checkpoint and init_checkpoint.get('learning_profile')==ENHANCED_PROFILE:
            config['learning_profile']=ENHANCED_PROFILE
        else:config['learning_profile']=validate_profile(config.get('learning_profile') or BASE_PROFILE)
        saved_settings={**config,'cache':previous_cache} if name in ('transformer-both','transformer-upgrade') else config
        atomic(SETTINGS,saved_settings)
        # V3 expects 80-wide bar features. Never point it at the 112-wide
        # 0.4.3 cache; the source directory may still be shared.
        v3_saved={**old,'source':config['source']}
        atomic(v3_dashboard.SETTINGS,v3_saved)
        config.update(operation=name if name in ('transformer-both','transformer-upgrade') else 'transformer',bank='',architecture=selected['schema'] if selected else TRANSFORMER_SCHEMA,
                      catalog_audit=str(audit.resolve()),clip_grad_norm=config['grad_clip'],
                      max_tokens=old['max_tokens'],window_seconds=old['window_seconds'],
                      **transformer_execution_settings(config))
        if selected:
            config.update(resume=selected['path'],batch_size=selected['training_layout'][0],
                          gradient_accumulation=selected['training_layout'][1])
        if init_checkpoint:
            config.update(init_checkpoint=init_checkpoint['path'])
        config['objective_version']=OBJECTIVE_VERSION
        if selected:
            config['objective_version']=selected.get('objective_version') or LEGACY_OBJECTIVE_VERSION
        if not selected:
            from reference_context_v4 import REFERENCE_POLICY
            config['reference_policy']=REFERENCE_POLICY
        atomic(folder/'config.json',config)
        command=[str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8','-u',str(ROOT/'work/mct_v4_worker.py'),'--job',str(folder)]
        with (folder/'console.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic(RECORD,dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),folder=str(folder)))
        message=('从检查点续训：'+selected['label']) if selected else (
            f'已用现有缓存启动 {VERSION} 微调，初始权重为 '+init_checkpoint['label'] if init_checkpoint else
            f'已开始 {VERSION} 多尺度重切片，校验通过后自动训练 Transformer' if name=='transformer-both' else
            f'已开始升级缓存，校验通过后自动训练 {VERSION} Transformer' if name=='transformer-upgrade'
            else f'已从零启动 {VERSION} Transformer 训练')
        return dict(ok=True,pid=child.pid,folder=str(folder),cache=config['cache'],message=message)
    bank,_=artifacts(source=config['source'],cache=config['cache'])
    bank_meta=read(Path(bank)/'manifest.json') if bank else {}
    compatible=bool(bank) and all(str(Path(bank_meta.get(k,'')).resolve()).casefold()==str(Path(config[k]).resolve()).casefold() for k in ('source','cache'))
    if name=='train' and not bank:raise ValueError('尚无完整 0.4.1 配置库，请先构建；不会重切音频')
    if name in ('build','both'):
        audits=sorted(BASE.glob('catalog-*/audit.json'),key=lambda p:p.stat().st_mtime,reverse=True)
        if not audits:raise ValueError('缺少标准/DX 与真实定数核对报告，不能构建配置库')
        config['catalog_audit']=str(audits[0].resolve())
    if name=='train' and not compatible:raise ValueError('已选择的官谱/音频缓存与配置库不匹配，请构建新配置库；旧库保留')
    reused=name=='train' or name=='both' and compatible
    if not reused and not (Path(config['cache'])/'official_profiles.json').is_file():raise ValueError('构建新库需要完整音频缓存；已有配置库训练无需重采音频')
    stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
    folder=BASE/stamp;folder.mkdir(parents=True)
    atomic(SETTINGS,config)
    config.update(operation='train' if reused else name,bank=bank if reused else str(folder/'bank'))
    atomic(folder/'config.json',config)
    command=[str(ROOT/'.venv/Scripts/python.exe'),'-X','utf8','-u',str(ROOT/'work/mct_v4_worker.py'),'--job',str(folder)]
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    atomic(RECORD,dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),folder=str(folder)))
    return dict(ok=True,pid=child.pid,folder=str(folder),message='已复用完整配置库，开始训练' if reused else '开始构建独立配置库，复用音频特征')
