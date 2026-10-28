"""Small controller imported by the existing dashboard (no torch at import)."""
import json,subprocess,sys,time,zipfile
from pathlib import Path
import psutil
from v3_worker import atomic
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'output-syntax-v3'
SETTINGS=Path(__file__).with_name('syntax_gui_config.json')
RECORD=BASE/'active.json'
DEFAULT=dict(source=str(ROOT.parent/'maidx'),cache='',batch_size=4,gradient_accumulation=8,
             epochs=15,learning_rate=.0002,weight_decay=.01,num_workers=2,clip_grad_norm=1.,
             max_tokens=2048,window_seconds=12,hours=8,compile=False)
RANGES=dict(batch_size=(int,1,8),gradient_accumulation=(int,1,64),epochs=(int,1,100),
            learning_rate=(float,1e-7,.01),weight_decay=(float,0,1),num_workers=(int,0,8),
            clip_grad_norm=(float,.01,100),max_tokens=(int,64,4096),window_seconds=(int,2,30),hours=(float,0,72))
def read(path,default=None):
    try:return json.loads(path.read_text(encoding='utf-8'))
    except (OSError,ValueError):return default or {}
def process(record):
    try:
        p=psutil.Process(record['pid'])
        if abs(p.create_time()-record['created'])>.1:return None
        if str(ROOT/'work'/'v3_worker.py').lower() not in ' '.join(p.cmdline()).lower():return None
        return p
    except (KeyError,psutil.Error):return None
def latest_checkpoint():
    """Return the newest structurally valid V3 checkpoint across all job folders.

    The active job record is only process state; a later cache/benchmark/failure must
    not hide a usable checkpoint produced by an earlier training job.
    """
    candidates=sorted(BASE.glob('*/latest.pt'),key=lambda p:p.stat().st_mtime,reverse=True)
    for candidate in candidates:
        try:
            if candidate.stat().st_size>1024*1024 and zipfile.is_zipfile(candidate):return candidate
        except OSError:pass
    return None

def _same_path(left, right):
    try:
        return str(Path(left).resolve()).casefold() == str(Path(right).resolve()).casefold()
    except (OSError, TypeError, ValueError):
        return False

def compatible_cache(path, config):
    """Return cache metadata only when it is safe to train with this config."""
    from chart_schema_v3 import SCHEMA, ALPHABET
    summary = read(Path(path) / 'schema.json')
    if not summary.get('complete'):
        return None
    if summary.get('schema') != SCHEMA or summary.get('alphabet') != ALPHABET:
        return None
    from structure_analyzer_v041 import ANALYZER
    if summary.get('semantic_structure') != ANALYZER:
        return None
    if summary.get('max_tokens') != config['max_tokens']:
        return None
    if summary.get('window_seconds') != config['window_seconds']:
        return None
    if not _same_path(summary.get('source'), config['source']):
        return None
    return summary

def latest_compatible_cache(config):
    """Find a completed compatible cache instead of silently rebuilding it."""
    cache_root = ROOT / 'cache-syntax-v3'
    candidates = sorted(
        (item for item in cache_root.glob('*') if item.is_dir()),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if compatible_cache(candidate, config):
            return candidate
    return None
def status():
    record=read(RECORD);folder=Path(record['folder']) if record.get('folder') else None
    progress=read(folder/'progress.json') if folder else {}
    result=read(folder/'result.json') if folder else {}
    if result.get('updated',0)>=progress.get('updated',0) and result:
        progress=result
    running=process(record) is not None
    if running and progress.get('state') not in ('paused','running'):progress['state']='running'
    if not running and progress.get('state') in ('running','paused'):progress['state']='interrupted'
    log=''
    if folder:
        try:
            with (folder/'console.log').open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-6000));log=f.read().decode('utf-8',errors='replace')
        except OSError:pass
    config={**DEFAULT,**read(SETTINGS)}
    summary=read(Path(config['cache'])/'schema.json') if config['cache'] else {}
    checkpoint=latest_checkpoint()
    return dict(config=config,progress=progress,active=running,folder=str(folder) if folder else '',log=log,
                cache=summary,checkpoint=str(checkpoint) if checkpoint else None,
                benchmark=read(folder/'benchmark.json') if folder else {})
def action(name,data):
    record=read(RECORD);p=process(record)
    if name in ('pause','resume','stop'):
        if not p:raise ValueError('没有运行中的 v3 任务')
        atomic(Path(record['folder'])/'control.json',dict(action={'pause':'pause','resume':'run','stop':'stop'}[name]))
        return {'ok':True,'message':'控制请求已提交，将在歌曲/优化器步边界生效'}
    if p:raise ValueError('v3 任务运行中，请先暂停或停止；运行期间不能改配置')
    config={**DEFAULT,**read(SETTINGS)}
    if name=='config':
        for key,value in data.items():
            if key in RANGES:
                typ,lo,hi=RANGES[key];v=typ(value)
                if isinstance(value,bool) or not lo<=v<=hi:raise ValueError('参数超出范围：'+key)
                config[key]=v
            elif key=='compile':
                if not isinstance(value,bool):raise ValueError('compile 必须是布尔值')
                config[key]=value
            elif key=='source':
                path=Path(value).resolve()
                if not path.is_dir():raise ValueError('官谱目录不存在')
                config[key]=str(path)
            else:raise ValueError('未知配置字段：'+key)
        atomic(SETTINGS,config);return {'ok':True}
    if name not in ('cache','train','both','benchmark','checkpoint_resume'):raise ValueError('未知 v3 操作')
    requested_name=name
    stamp=time.strftime('%Y%m%d-%H%M%S')+'-'+str(time.time_ns()%1000000)
    folder=BASE/stamp
    reused_cache=False
    if name=='cache':
        config['cache']=str(ROOT/'cache-syntax-v3'/stamp)
    elif name=='both':
        reusable=latest_compatible_cache(config)
        if reusable:
            config['cache']=str(reusable.resolve())
            name='train'
            reused_cache=True
        else:
            config['cache']=str(ROOT/'cache-syntax-v3'/stamp)
    elif not config['cache'] or not read(Path(config['cache'])/'schema.json').get('complete'):
        raise ValueError('请先完整重新切片；旧缓存或未完成缓存不可用于 v3 训练')
    if name not in ('cache','both') and not compatible_cache(config['cache'],config):
        raise ValueError('缓存与当前语法、数据源或切片参数不兼容，请重新切片')
    if name=='checkpoint_resume':
        checkpoint=latest_checkpoint()
        if not checkpoint:raise ValueError('没有找到可续训的有效 V3 检查点')
        config['resume']=str(checkpoint)
    else:config.pop('resume',None)
    folder.mkdir(parents=True,exist_ok=False)
    atomic(SETTINGS,{k:v for k,v in config.items() if k!='resume'})
    atomic(folder/'job.json',dict(mode='train' if name=='checkpoint_resume' else name,
                                  requested_mode=requested_name,cache_reused=reused_cache,
                                  cache=config['cache'],config=config))
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0)
    with (folder/'console.log').open('w',encoding='utf-8') as log:
        proc=subprocess.Popen([sys.executable,'-X','utf8','-u',str(ROOT/'work'/'v3_worker.py'),'--job',str(folder/'job.json')],
            cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,creationflags=flags,
            env={**__import__('os').environ,'PYTHONUTF8':'1','PYTHONIOENCODING':'utf-8'})
    atomic(RECORD,dict(pid=proc.pid,created=psutil.Process(proc.pid).create_time(),folder=str(folder)))
    return dict(ok=True,pid=proc.pid,folder=str(folder),cache=config['cache'],cache_reused=reused_cache)
