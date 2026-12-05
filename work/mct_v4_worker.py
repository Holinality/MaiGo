"""One owned job with explicit completion, failure, pause and stop states."""
import argparse
import json
from pathlib import Path
import time
import traceback
import utf8_runtime
from mct_v4_core import atomic_json


class Stopped(Exception):
    pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job',type=Path,required=True)
    a=p.parse_args(); folder=a.job.resolve()
    config=json.loads((folder/'config.json').read_text(encoding='utf-8'))
    import os,psutil
    from mct_v4_dashboard import RECORD
    atomic_json(RECORD,dict(pid=os.getpid(),created=psutil.Process().create_time(),folder=str(folder)))
    latest={}; started=time.monotonic()
    def progress(**values):
        latest.update(values); latest['state']='running'; latest['updated']=time.time()
        try:atomic_json(folder/'progress.json',latest)
        except OSError as exc:print('进度文件暂时被占用，训练继续：'+str(exc),flush=True)
        print(json.dumps(values,ensure_ascii=False),flush=True)
    def control():
        while True:
            try: action=json.loads((folder/'control.json').read_text(encoding='utf-8')).get('action','run')
            except (OSError,ValueError): action='run'
            if action=='stop': raise Stopped()
            if config.get('hours',8)>0 and time.monotonic()-started>config.get('hours',8)*3600:
                raise Stopped('已达到时限')
            if action!='pause': return
            try:atomic_json(folder/'progress.json',{**latest,'state':'paused','updated':time.time()})
            except OSError:pass
            time.sleep(.2)
    try:
        operation=config['operation']; bank=Path(config['bank'])
        if operation in ('transformer','transformer-both','transformer-upgrade'):
            # Guard direct/old worker launches too: a completed cache is not
            # trainable when the catalog audit belongs to another source.
            source=Path(config['source']).resolve()
            audit=json.loads(Path(config['catalog_audit']).read_text(encoding='utf-8'))
            chart_rows=audit.get('charts',[])
            in_source=sum(Path(row['chart']).resolve().is_relative_to(source) for row in chart_rows)
            if not chart_rows or in_source!=len(chart_rows):
                raise ValueError('当前训练集与定数审核快照不匹配；拒绝先切片后空训，请从 GUI 重新选择并核对当前数据源')
            from v3_worker import train as train_transformer, Reporter, StopJob
            report=Reporter(folder)
            report.update(state='running',stage='starting',operation=operation,architecture='context_transformer')
            try:
                cache_audit=None
                if operation in ('transformer-both','transformer-upgrade'):
                    from train_syntax_v3 import build_cache
                    cache=Path(config['cache'])
                    from context_transformer_v4 import ContextChartTransformer043,ContextChartTransformer060
                    multiscale=config.get('architecture') in (ContextChartTransformer043.architecture,
                                                             ContextChartTransformer060.architecture)
                    mert=config.get('architecture')==ContextChartTransformer060.architecture
                    report.update(stage='cache',message='正在创建 MERT + 原生频谱双流缓存' if mert else
                                  '正在创建多尺度语义训练缓存' if multiscale else '正在创建旧版语义训练缓存')
                    if operation=='transformer-upgrade':
                        if mert:raise ValueError('0.6 MERT 必须重新切片，不能升级旧小节缓存')
                        from upgrade_multiscale_cache import upgrade
                        report.update(stage='cache-upgrade',message='复用旧音频特征，重建多尺度小节摘要')
                        upgrade(config['upgrade_from'],cache,
                                progress=lambda values:report.update(**values),control=report.control)
                    else:
                        build_cache(Path(config['source']),cache,max_tokens=config['max_tokens'],
                                    window_seconds=config['window_seconds'],semantic_structure=True,
                                    multiscale_audio=multiscale,mert_audio=mert,
                                    mert_device=config.get('mert_device','auto'),mert_model=config.get('mert_model'),
                                    section_annotations=audit.get('section_annotations', {}),
                                    progress=lambda values:report.update(**values),control=report.control)
                    from mct_v4_dashboard import semantic_cache_state
                    from musical_structure import MULTISCALE_AUDIO_SCHEMA
                    state=semantic_cache_state(cache,config['source'],
                                               MULTISCALE_AUDIO_SCHEMA if multiscale else 'bar-mean80-v1',
                                               require_mert=mert)
                    if not state['semantic_cache_ready']:
                        raise ValueError('新缓存完成后校验失败：'+state['cache_reason'])
                    if mert:
                        from mert_cache_audit import verify_training_cache
                        cache_audit=verify_training_cache(cache,report)
                    from mct_v4_dashboard import SETTINGS,read
                    saved=read(SETTINGS)
                    if operation=='transformer-both' or saved.get('cache')==config.get('upgrade_from'):
                        atomic_json(SETTINGS,{**saved,'cache':str(cache)})
                    report.update(stage='cache-complete',message='语义缓存校验通过，准备训练 Transformer')
                train_transformer(config,Path(config['cache']),folder,report,cache_audit=cache_audit)
            except StopJob as exc:
                reason = str(exc) or '任务已在安全边界停止'
                raise Stopped(reason + '；已完成的缓存或 Transformer 检查点保留') from exc
            from checkpoint_store import latest
            result=dict(architecture=config['architecture'],checkpoint=str(latest(folder) or ''),
                        generation_validated=False)
            atomic_json(folder/'result.json',dict(state='complete',stage=operation,result=result,updated=time.time()))
            return
        if operation in ('build','both'):
            from mct_v4_bank import build
            progress(stage='bank',batch=0,batches=0)
            result=build(config['source'],config['cache'],bank,catalog_audit=config.get('catalog_audit'),limit=config.get('limit',0),progress=progress,control=control)
            atomic_json(folder/'bank-result.json',result)
        if operation in ('train','both'):
            from mct_v4_train import train
            result=train(bank,folder,epochs=config.get('epochs',15),batch_size=config.get('batch_size',512),
                         learning_rate=config.get('learning_rate',.0003),audit_samples=config.get('audit_samples',64),
                         weight_decay=config.get('weight_decay',.01),grad_clip=config.get('grad_clip',1.),
                         progress=progress,control=control)
        atomic_json(folder/'result.json',dict(state='complete',stage=operation,result=result,updated=time.time()))
    except Stopped as exc:
        atomic_json(folder/'result.json',dict(state='stopped',message=str(exc) or '用户停止；已完成的独立产物保留',updated=time.time()))
    except Exception as exc:
        traceback.print_exc()
        atomic_json(folder/'result.json',dict(state='failed',error=str(exc),updated=time.time()))
        raise SystemExit(1)


if __name__=='__main__':
    main()
