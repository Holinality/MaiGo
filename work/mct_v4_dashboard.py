"""V5 dashboard state without torch; legacy 0.4.x artifacts remain explicit."""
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
from core_version import BASELINE_ENGINE, CORE_VERSION, TRANSFORMER_ENGINE
from model_registry import is_generation_only, require_training_checkpoint
from runtime_python import python_executable

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output-mct-v4'
RECORD=BASE/'active.json'
SETTINGS=Path(__file__).with_name('mct_v4_config.json')
SCHEMA='mct-phrase-context-0.4.0'
RISK_POLICY='maimuri-rule-supervision-temporal-3'
SEMANTIC_ANALYZER='allin1-1.1.0-harmonix-fold0-mct-torch-na'
TRANSFORMER_SCHEMA='mct-context-event-transformer-0.6.0-mert'
PREVIOUS_TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.3-multiscale'
LEGACY_TRANSFORMER_SCHEMA='mct-context-event-transformer-0.4.1-semantic'
TRANSFORMER_SCHEMAS=(TRANSFORMER_SCHEMA,PREVIOUS_TRANSFORMER_SCHEMA,LEGACY_TRANSFORMER_SCHEMA)
SLICE_DEFAULTS = {'max_tokens': 2048, 'window_seconds': 12}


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


def audit_training_source(source, catalog_dir, *, local_levels=False):
    """Pin exact matches and separately label usable community charts.

    Local display levels are approximate. Missing SD/DX tags remain unknown;
    they are never represented as verified constants or guessed DX charts.
    """
    from chart_catalog import audit as build_audit
    if type(local_levels) is not bool or (local_levels and catalog_dir is not None):
        raise ValueError('本地等级模式不能同时使用定数目录')
    if catalog_dir is None:
        if not local_levels and Path(source).resolve() != (ROOT/'examples'/'training-demo').resolve():
            raise ValueError('缺少标准/DX 与真实定数核对报告。可勾选“使用本地等级”或按 docs/INSTALLATION.md 准备训练定数目录')
        # The synthetic demo and explicit offline mode have no verified identities.
        # Resolve nothing as verified, and retain only explicit local labels.
        snapshot=dict(charts=[],retrieved_at=None)
    else:
        snapshot_file=Path(catalog_dir)/'snapshot.json'
        if not snapshot_file.is_file():
            raise ValueError('定数目录缺少 snapshot.json，无法核对当前训练集')
        snapshot=json.loads(snapshot_file.read_text(encoding='utf-8'))
    report=build_audit(source,snapshot)
    if catalog_dir is None:
        report['local_levels_only' if local_levels else 'local_demo_only']=True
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
        row.update(catalog_status=row['status'],status='weak',constant=level,chart_type=hint or 'unknown',
                   level_source='local_display_approximation',
                   chart_type_source='explicit_local_tag' if hint else 'unknown')
        weak+=1
    report['counts']=dict(Counter(row['status'] for row in report['charts']))
    report['label_policy']='content-verified-or-local-display-with-unknown-type-v2'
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
    checkpoints=transformer_checkpoints()
    generation_checkpoints=[item for item in checkpoints if generation_ready(item)]
    training_checkpoints=[item for item in checkpoints if not is_generation_only(item)]
    from model_import import external_engine_item
    imported=external_engine_item((TRANSFORMER_SCHEMA,))
    if imported and generation_ready(imported):
        describe_generation_modes(imported)
    else:
        imported=None
    generation_checkpoints=add_newer_external_checkpoint(generation_checkpoints,imported)
    from model_registry import decorate_checkpoints, default_checkpoint
    generation_checkpoints=decorate_checkpoints(ROOT,generation_checkpoints)
    engines=generation_engines(ready.get('checkpoint') if bank else None,generation_checkpoints)
    default_generation_checkpoint=default_checkpoint(generation_checkpoints) if any(
        item['kind']==TRANSFORMER_ENGINE for item in engines) else ''
    state=read(folder/'progress.json') if folder else {}
    result=read(folder/'result.json') if folder else {}
    if result:
        state={**state,**{k:v for k,v in result.items() if k!='stage'},'operation':result.get('stage') or state.get('operation')}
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
    old_config=v3_dashboard.status()['config']
    saved.update(transformer_controls(saved,old_config))
    for key,default in SLICE_DEFAULTS.items():
        saved.setdefault(key,old_config.get(key,default))
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    cache_state=semantic_cache_state(saved.get('cache',''),saved.get('source',''),MULTISCALE_AUDIO_SCHEMA,require_mert=True)
    from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE
    from context_objective_version import OBJECTIVE_VERSION, SUPPORTED_OBJECTIVES
    objective = state.get('objective_version')
    if folder and not objective:
        objective = read(folder/'metadata.json').get('objective_version')
    if folder and active and not objective:
        objective = read(folder/'config.json').get('objective_version')
    if objective in SUPPORTED_OBJECTIVES:
        state['training_version'] = objective.split('-')[1]
    from mert_audio import available as mert_available
    return dict(app_name=APP_NAME,version=VERSION,core_version=CORE_VERSION,pipeline_revision='mert-dual-v1',learning_profiles=[BASE_PROFILE,ENHANCED_PROFILE],active=active,progress=state,progress_age_seconds=progress_age,
                objective_version=OBJECTIVE_VERSION,
                progress_stalled=progress_stalled,bank=bank,checkpoint=ready.get('checkpoint'),
                view=view(state,evaluation),job_folder=str(folder) if folder else '',
                ready=ready,overview=overview(BASE),config=saved,log=log,
                evaluation=evaluation,transformer_checkpoints=training_checkpoints,transformer_schema=TRANSFORMER_SCHEMA,
                generation_checkpoints=generation_checkpoints,
                generation_engines=engines,
                default_generation_checkpoint=default_generation_checkpoint,
                default_generation_engine=TRANSFORMER_ENGINE if default_generation_checkpoint else '',
                mert=mert_available(),
                upgrade_cache_ready=False,
                upgrade_cache_reason='0.6 MERT 需要重新切片并提取双流缓存',**cache_state)


def semantic_cache_state(cache,source='',expected_schema=None,require_mert=False):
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
    if require_mert:
        from mert_audio import validate_schema as validate_mert_schema
        try:
            validate_mert_schema(schema)
        except ValueError:
            return dict(semantic_cache_ready=False,cache_reason='该缓存缺少完整的 MERT 1024 维 / 75 Hz 语义特征契约；请重新切片训练')
        if 'splits' in schema and not all(schema['splits'].get(k,0)>0 for k in ('train','validation')):
            return dict(semantic_cache_ready=False,cache_reason='缓存清单中缺少训练或验证切片')
        try:
            with (root/'index.jsonl').open(encoding='utf-8') as stream:
                row=json.loads(stream.readline())
            # This runs on every GUI refresh. The worker checks every row and
            # reads all feature contents before allocating the training model.
            found=all((root/row[key]).is_file() for key in ('mert_file','mert_global_file','plan_file'))
            if found:
                import numpy as np
                with np.load(root/row['plan_file'],allow_pickle=False) as plan:
                    found='mert_bar_audio' in plan.files
        except (OSError,ValueError,KeyError,TypeError,EOFError,zipfile.BadZipFile):
            found=False
        if not found:
            return dict(semantic_cache_ready=False,cache_reason='MERT 特征索引为空或文件不完整；请重新切片训练')
    if not (root/'index.jsonl').is_file():
        return dict(semantic_cache_ready=False,cache_reason='缓存缺少事件索引 index.jsonl')
    return dict(semantic_cache_ready=True,cache_slice_settings={key:schema[key] for key in SLICE_DEFAULTS if key in schema},cache_reason=(
        '缓存版本匹配，开训时逐首核验音频与小节标注' if require_mert else
        '多尺度语义缓存校验通过' if required==MULTISCALE_AUDIO_SCHEMA else '旧版检查点原缓存校验通过'))


def generation_ready(item):
    from learning_profile_v4 import require_generation_training
    from mert_audio import validate_schema
    if item.get('schema') != TRANSFORMER_SCHEMA:
        return False
    try:
        validate_schema(item)
        require_generation_training(item)
    except (TypeError, ValueError):
        return False
    return True


def describe_generation_modes(item):
    from generation_permits import load_checkpoint_permit
    permit=load_checkpoint_permit(item['path'])
    item['generation_permit']=permit or None
    item['capabilities']=(permit.get('capabilities',[]) if permit else
        [f'{kind}:{mode}:d{difficulty}' for kind in ('standard','dx')
         for mode in ('audio','fit') for difficulty in range(1,8)])
    if item.get('song_planner_schema'):
        allowed={f'dx:{mode}:d{d}' for mode in ('audio','fit') for d in range(2,7)}
        item['capabilities']=[cap for cap in item['capabilities'] if cap in allowed]


def transformer_checkpoints(certified_only=False, *, generation_only=False):
    from checkpoint_store import records
    from model_registry import decorate_checkpoints, named_models
    from context_objective_version import SUPPORTED_OBJECTIVES
    schemas=(TRANSFORMER_SCHEMA,) if generation_only else TRANSFORMER_SCHEMAS
    items=[]
    sources=[]
    for folder in BASE.glob('*'):
        if not folder.is_dir():continue
        for item in records(folder):
            sources.append((folder,item))
    seen={str(Path(item['path']).resolve()).casefold() for _,item in sources}
    try:
        registered=named_models(ROOT)
    except (OSError,ValueError,KeyError):
        registered=[]
    for named in registered:
        path=Path(named['path'])
        if str(path.resolve()).casefold() in seen:continue
        for item in records(path.parent):
            if Path(item['path']).resolve()==path.resolve():
                sources.append((path.parent,item));seen.add(str(path.resolve()).casefold())
                break
    for folder,item in sources:
            if item.get('schema') not in schemas:continue
            if item['schema']==TRANSFORMER_SCHEMA:
                from mert_audio import validate_schema as validate_mert_schema
                try:
                    validate_mert_schema(item)
                except ValueError:
                    continue
            if generation_only and not generation_ready(item):
                continue
            describe_generation_modes(item)
            permit=item['generation_permit']
            if certified_only and not permit:continue
            state='已预认证' if permit else '生成时严格验收'
            version=(item.get('model_version') or (
                '0.6.0' if item['schema']==TRANSFORMER_SCHEMA else
                '0.4.3 旧权重' if item['schema']==PREVIOUS_TRANSFORMER_SCHEMA else '0.4.1 旧权重')
            )
            mechanism=('MERT + 原生双流' if item['schema']==TRANSFORMER_SCHEMA else
                       '强化规划/长音' if item.get('learning_profile')=='plan-sustain-v1' else '基础机制')
            best_mark=' · 验证最佳' if item.get('is_best') else ''
            if is_generation_only(item):
                head=' + 全曲规划' if item.get('song_planner_schema') is not None else ''
                item['label']=f"{CORE_VERSION} · {version} · {mechanism}{head} · 仅生成 · {folder.name} · {state}"
            else:
                item['label']=f"{CORE_VERSION} · {version} · {mechanism} · {folder.name} · 第 {item['next_epoch']} 轮 / Batch {item['next_batch']} · {item['updates']} 次更新{best_mark} · {state}"
            items.append(item)
    return decorate_checkpoints(ROOT,sorted(items,key=lambda x:(x['updates'],x.get('saved_at',0)),reverse=True))


def generation_engines(planner_checkpoint, checkpoints):
    """Return only engines whose complete local artifacts can currently run."""
    engines=[]
    if planner_checkpoint and Path(planner_checkpoint).is_file():
        engines.append(dict(kind=BASELINE_ENGINE,label=f'{CORE_VERSION} 配置规划器 · 基线',
                            description='音频条件规划、配置检索与独立规则验收'))
    usable=[item for item in checkpoints
            if item.get('schema')==TRANSFORMER_SCHEMA and Path(item.get('path','')).is_file()]
    if engines and usable:
        default=next((item for item in usable if item.get('is_default')),None)
        engines.append(dict(kind=TRANSFORMER_ENGINE,label=(f"{default['model_name']} · Transformer 基准" if default else f'{CORE_VERSION} Transformer · MERT 双流'),
                            description='MERT 音乐语义 + 原生频谱、事件解码与段落规划'))
        if default:engines.reverse()
    return engines


def add_newer_external_checkpoint(checkpoints, imported):
    """Keep local checkpoints and add one external snapshot only when newer."""
    result=list(checkpoints)
    newest_local=max((float(item.get('saved_at') or 0.) for item in result),default=0.)
    if (imported is not None and float(imported.get('saved_at') or 0.)>newest_local
            and all(item.get('path')!=imported.get('path') for item in result)):
        result.append(imported)
    return result


def select_finetune_checkpoint(candidates,requested='',source=None):
    if requested:
        wanted=str(Path(requested).resolve()).casefold()
        selected=next((item for item in candidates if str(Path(item['path']).resolve()).casefold()==wanted),None)
        if selected:
            require_training_checkpoint(selected)
        return selected
    candidates=[item for item in candidates if not is_generation_only(item)]
    # Updates restart at zero on finetune. Sorting by updates alone hides a
    # completed adaptation behind its older pretraining checkpoint.
    completed=[]
    for item in candidates:
        folder=Path(item['path']).parent
        config=read(folder/'config.json');result=read(folder/'result.json')
        same_source=not source or str(Path(config.get('source','')).resolve()).casefold()==str(Path(source).resolve()).casefold()
        if same_source and config.get('init_checkpoint') and result.get('state')=='complete':
            completed.append(item)
    if completed:
        verified=[item for item in completed if item.get('is_best')]
        return max(verified or completed,key=lambda item:item.get('saved_at',0))
    best=[item for item in candidates if item.get('is_best')]
    return max(best,key=lambda item:item.get('saved_at',0)) if best else (candidates[0] if candidates else None)


def action(name,data):
    from musical_structure import MULTISCALE_AUDIO_SCHEMA
    p=process();rec=read(RECORD)
    if name in ('pause','resume','stop'):
        if not p:raise ValueError('没有运行中的 MCT 任务')
        atomic(Path(rec['folder'])/'control.json',dict(action={'pause':'pause','resume':'run','stop':'stop'}[name]))
        return dict(ok=True,message='请求已提交，在安全步骤边界生效')
    if p:raise ValueError('MCT 任务已在运行，不能重复启动或修改参数')
    if name=='transformer-upgrade':raise ValueError('0.6 MERT 需要重新切片并提取双流缓存')
    if name not in ('build','train','both','save','transformer','transformer-both','transformer-upgrade','transformer-resume','transformer-finetune'):raise ValueError('未知 MCT 操作')
    data=dict(data)
    # Opt in per launch. Do not persist this override in saved defaults or
    # change the pinned source audit of an existing training checkpoint.
    local_levels=data.pop('local_levels',False)
    if type(local_levels) is not bool or (local_levels and name not in ('transformer','transformer-both','transformer-finetune')):
        raise ValueError('本地等级选项只适用于双流新训和微调')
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
        require_training_checkpoint(selected)
        from context_objective_version import SUPPORTED_OBJECTIVES
        if selected.get('objective_version') not in (*SUPPORTED_OBJECTIVES,None):
            raise ValueError('未知检查点训练目标，不能续训')
    import v3_dashboard
    old=v3_dashboard.status()['config']
    from training_schedule import CAUSAL_SUFFIX_POLICY
    config={'source':old['source'],'cache':old['cache'],'epochs':15,'batch_size':512,
            'learning_rate':.0003,'audit_samples':256,'hours':8,'weight_decay':.01,'grad_clip':1.,
            'early_stopping_patience':5,'warmup_fraction':.05,'min_lr_ratio':.1,
            'causal_prefix_policy':CAUSAL_SUFFIX_POLICY,
            **{key:old.get(key,default) for key,default in SLICE_DEFAULTS.items()},**read(SETTINGS)}
    config.update(transformer_controls(config,old))
    config.pop('init_checkpoint',None);config.pop('resume',None)
    config['audit_samples']=max(256,int(config.get('audit_samples',256)))
    ranges={'epochs':(int,1,100),'batch_size':(int,1,8),'gradient_accumulation':(int,1,64),'num_workers':(int,0,8),'learning_rate':(float,1e-6,.01),
            'hours':(float,0,72),'audit_samples':(int,256,4096),'weight_decay':(float,0,1),'grad_clip':(float,.01,100),
            'early_stopping_patience':(int,1,50),'warmup_fraction':(float,0,.5),'min_lr_ratio':(float,.01,1),
            'max_tokens':(int,64,4096),'window_seconds':(int,2,30)}
    for key,value in data.items():
        if key in ranges:
            kind,lo,hi=ranges[key]
            try:num=kind(value)
            except (TypeError,ValueError,OverflowError) as exc:raise ValueError('参数无效：'+key) from exc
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
        elif key=='mert_model' and name in ('save','transformer-both'):
            directory=str(value or '').strip()
            path=Path(directory).expanduser().resolve() if directory else None
            if path is not None and not path.is_dir():raise ValueError('本地 MERT 模型目录不存在')
            config[key]=str(path) if path is not None else ''
        elif key=='learning_profile':
            from learning_profile_v4 import validate_profile
            config[key]=validate_profile(value)
        elif key=='causal_prefix_policy':
            from training_schedule import CAUSAL_SUFFIX_POLICY
            if value not in ('off',CAUSAL_SUFFIX_POLICY):raise ValueError('未知因果后缀训练策略')
            config[key]=value
        else:raise ValueError('未知参数：'+key)
    if name=='save':
        atomic(SETTINGS,config);return dict(ok=True,message='已保存 MCT 参数，下一次启动生效')
    if name in ('transformer','transformer-both','transformer-upgrade','transformer-resume','transformer-finetune'):
        from context_objective_version import LEGACY_OBJECTIVE_VERSION, OBJECTIVE_VERSION
        source_audit=None
        if selected:
            if str(Path(config['cache']).resolve()).casefold()!=str(Path(selected['cache']).resolve()).casefold():
                raise ValueError('续训必须选择该检查点原有缓存，无需重新切片')
            audit=Path(selected['catalog_audit'])
            if not audit.is_file():raise ValueError('续训所需原定数核对快照缺失')
            if config['epochs']<selected['next_epoch']:raise ValueError('所填总轮数已完成，请增加总轮数')
        else:
            if local_levels:
                source_audit=audit_training_source(config['source'],None,local_levels=True)
            else:
                audits=sorted(BASE.glob('catalog-*/audit.json'),key=lambda p:p.stat().st_mtime,reverse=True)
                source_audit=audit_training_source(config['source'],audits[0].parent if audits else None)
        stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
        folder=BASE/stamp
        previous_cache=config.get('cache','')
        cache_slice_settings={}
        if name=='transformer-both':
            # A new directory is mandatory: an old/incomplete cache is never overwritten.
            config['cache']=str((ROOT/'cache-syntax-v3'/(stamp+'-mct060-mert')).resolve())
        else:
            expected='bar-mean80-v1' if selected and selected['schema']==LEGACY_TRANSFORMER_SCHEMA else None
            selected_schema=selected['schema'] if selected else TRANSFORMER_SCHEMA
            state=semantic_cache_state(config.get('cache',''),config.get('source',''),
                                       expected or MULTISCALE_AUDIO_SCHEMA,
                                       require_mert=selected_schema==TRANSFORMER_SCHEMA)
            if not state['semantic_cache_ready']:raise ValueError(state['cache_reason']+'；请点“语义重切片并训练”')
            cache_slice_settings=state.get('cache_slice_settings',{})
        folder.mkdir(parents=True)
        if source_audit is not None:
            audit=folder/'source-audit.json'
            atomic(audit,source_audit)
        # Planner Batch=512 is never reused for a 38M event Transformer.
        # Keep the last usable cache selected until the new cache is complete.
        # A failed/stopped upgrade must not strand the GUI on a partial path.
        if init_checkpoint:config['learning_rate']=min(config['learning_rate'],2e-5)
        from learning_profile_v4 import BASE_PROFILE,ENHANCED_PROFILE,validate_profile
        if selected:config['learning_profile']=selected.get('learning_profile') or BASE_PROFILE
        elif init_checkpoint and init_checkpoint.get('learning_profile')==ENHANCED_PROFILE:
            config['learning_profile']=ENHANCED_PROFILE
        else:config['learning_profile']=validate_profile(config.get('learning_profile') or BASE_PROFILE)
        if not selected and not init_checkpoint and 'learning_profile' not in data:
            config['learning_profile']=ENHANCED_PROFILE
        saved_settings={**config,'cache':previous_cache} if name in ('transformer-both','transformer-upgrade') else config
        atomic(SETTINGS,saved_settings)
        # V3 expects 80-wide bar features. Never point it at the 112-wide
        # 0.4.3 cache; the source directory may still be shared.
        v3_saved={**old,'source':config['source']}
        atomic(v3_dashboard.SETTINGS,v3_saved)
        config.update(operation=name if name in ('transformer-both','transformer-upgrade') else 'transformer',bank='',architecture=selected['schema'] if selected else TRANSFORMER_SCHEMA,
                      catalog_audit=str(audit.resolve()),clip_grad_norm=config['grad_clip'],
                      **transformer_execution_settings(config))
        config.update(cache_slice_settings)
        config.pop('audit_samples',None)
        if selected:
            config.update(resume=selected['path'],batch_size=selected['training_layout'][0],
                          gradient_accumulation=selected['training_layout'][1])
            config['causal_prefix_policy']=selected.get('causal_prefix_policy','off')
        if init_checkpoint:
            config.update(init_checkpoint=init_checkpoint['path'])
        config['objective_version']=OBJECTIVE_VERSION
        if selected:
            config['objective_version']=selected.get('objective_version') or LEGACY_OBJECTIVE_VERSION
        if not selected:
            from reference_context_v4 import REFERENCE_POLICY
            config['reference_policy']=REFERENCE_POLICY
        atomic(folder/'config.json',config)
        command=[str(python_executable()),'-X','utf8','-u',str(ROOT/'work/mct_v4_worker.py'),'--job',str(folder)]
        with (folder/'console.log').open('w',encoding='utf-8') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        atomic(RECORD,dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),folder=str(folder)))
        message=('从检查点续训：'+selected['label']) if selected else (
            f'已用现有缓存启动 {VERSION} 微调，初始权重为 '+init_checkpoint['label'] if init_checkpoint else
            f'已开始 {VERSION} 多尺度重切片，校验通过后自动训练 Transformer' if name=='transformer-both' else
            f'已开始升级缓存，校验通过后自动训练 {VERSION} Transformer' if name=='transformer-upgrade'
            else f'已从零启动 {VERSION} Transformer 训练')
        if source_audit and source_audit.get('local_levels_only'):
            message+='（使用谱面本地近似等级，未核对官方定数）'
        if source_audit and source_audit.get('local_demo_only'):
            message+='（合成示例仅使用本地难度弱标签）'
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
    command=[str(python_executable()),'-X','utf8','-u',str(ROOT/'work/mct_v4_worker.py'),'--job',str(folder)]
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    atomic(RECORD,dict(pid=child.pid,created=psutil.Process(child.pid).create_time(),folder=str(folder)))
    return dict(ok=True,pid=child.pid,folder=str(folder),message='已复用完整配置库，开始训练' if reused else '开始构建独立配置库，复用音频特征')
