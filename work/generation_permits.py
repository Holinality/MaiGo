"""Content-bound generation certification and publication receipts for MCT 0.4.1."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

CHECKPOINT_SCHEMA = 'mct-generation-checkpoint-permit/2'
PUBLICATION_SCHEMA = 'mct-generation-publication-receipt/1'
_PERMIT_CACHE = {}


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):return {}


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def same_path(left,right):
    try:return str(Path(left).resolve()).casefold()==str(Path(right).resolve()).casefold()
    except (OSError,TypeError):return False


def checkpoint_permit_path(checkpoint):return Path(checkpoint).with_suffix('.generation-permit.json')


def verify_case(composition_path,checkpoint,planner,mode,chart_type,difficulty):
    composition_path=Path(composition_path).resolve();data=read(composition_path)
    if difficulty not in range(1,8):raise ValueError('QA 难度槽无效')
    if not data.get('passed') or not data.get('quality',{}).get('passed') or data.get('quality',{}).get('issues'):
        raise ValueError(f'QA 质量验收未通过：{composition_path}')
    transformer=data.get('transformer') or {}
    if not same_path(transformer.get('checkpoint'),checkpoint):raise ValueError(f'QA 使用了另一 Transformer：{composition_path}')
    if transformer.get('chart_type')!=chart_type:raise ValueError(f'QA 谱面类型不匹配：{composition_path}')
    actual_mode=data.get('mode') or ('fit' if data.get('timing',{}).get('source')=='source_chart' else 'audio')
    if actual_mode!=mode:raise ValueError(f'QA 模式不匹配：{composition_path}')
    output=Path(data.get('output',''));audio=Path(data.get('audio',''))
    if not output.is_file() or not audio.is_file():raise ValueError(f'QA 歌曲包不完整：{composition_path}')
    if data.get('difficulty') is not None and data.get('difficulty')!=difficulty:
        raise ValueError(f'QA 难度槽不匹配：{composition_path}')
    if f'&inote_{difficulty}=' not in output.read_text(encoding='utf-8-sig'):
        raise ValueError(f'QA 输出不包含 difficulty={difficulty} 谱面：{composition_path}')
    receipt=read(data.get('publication_receipt',''))
    bound_planner=receipt.get('planner') or {}
    if (not verify_publication(output) or not same_path(bound_planner.get('checkpoint'),planner) or
            bound_planner.get('sha256')!=sha256(planner)):
        raise ValueError(f'QA 缺少与当前规划器绑定的发布回执：{composition_path}')
    attempts=[row for row in data.get('attempts',[]) if row.get('passed') and row.get('gate',{}).get('passed')]
    if not attempts:raise ValueError(f'QA 缺少通过的整谱门禁：{composition_path}')
    gate=attempts[-1]['gate'];report_path=Path(gate.get('report',''));report=read(report_path);accepted=Path(gate.get('output',''))
    if not accepted.is_file() or not report_path.is_file():raise ValueError(f'QA 门禁证据缺失：{composition_path}')
    digest=sha256(accepted)
    if (report.get('engine')!='MaiMuriDX' or report.get('passed') is not True or report.get('parse_errors') or
            report.get('static_count')!=0 or report.get('dynamic_count')!=0 or report.get('sha256')!=digest or sha256(output)!=digest):
        raise ValueError(f'QA 内容与 MaiMuriDX 回执不一致：{composition_path}')
    return {'mode':mode,'chart_type':chart_type,'difficulty':difficulty,'composition':str(composition_path),'output':str(output.resolve()),
            'output_sha256':digest,'validation_report':str(report_path.resolve()),'validation_sha256':sha256(report_path),
            'attempts':len(data.get('attempts',[])),'metrics':data.get('quality',{}).get('metrics',{})}


def certify_checkpoint(checkpoint,planner,cases):
    checkpoint=Path(checkpoint).resolve();planner=Path(planner).resolve()
    if not checkpoint.is_file() or not planner.is_file():raise FileNotFoundError('检查点或规划器不存在')
    verified=[verify_case(path,checkpoint,planner,mode,chart_type,difficulty) for chart_type,mode,difficulty,path in cases]
    document={'schema':CHECKPOINT_SCHEMA,'created':time.time(),'checkpoint':str(checkpoint),
              'checkpoint_size':checkpoint.stat().st_size,'checkpoint_sha256':sha256(checkpoint),'planner':str(planner),
              'planner_size':planner.stat().st_size,'planner_sha256':sha256(planner),
              'capabilities':sorted({f"{row['chart_type']}:{row['mode']}:d{row['difficulty']}" for row in verified}),'cases':verified,
              'scope':'Only listed chart_type:mode:difficulty capabilities are certified; every output still needs a fresh full-chart gate.'}
    from mct_v4_core import atomic_json
    target=checkpoint_permit_path(checkpoint);atomic_json(target,document);return target,document


def load_checkpoint_permit(checkpoint):
    checkpoint=Path(checkpoint).resolve();permit_path=checkpoint_permit_path(checkpoint);document=read(permit_path)
    try:
        planner=Path(document['planner'])
        checkpoint_stat=checkpoint.stat();permit_stat=permit_path.stat();planner_stat=planner.stat()
        cache_key=(str(checkpoint),checkpoint_stat.st_size,checkpoint_stat.st_mtime_ns,
                   permit_stat.st_size,permit_stat.st_mtime_ns,str(planner.resolve()),planner_stat.st_size,planner_stat.st_mtime_ns)
        cached=_PERMIT_CACHE.get(cache_key)
        if cached is not None:return cached
        if (document.get('schema')!=CHECKPOINT_SCHEMA or not same_path(document['checkpoint'],checkpoint) or
                checkpoint_stat.st_size!=document['checkpoint_size'] or sha256(checkpoint)!=document['checkpoint_sha256'] or
                planner_stat.st_size!=document['planner_size'] or sha256(planner)!=document['planner_sha256'] or
                not document.get('capabilities') or not document.get('cases')):return {}
        # Retain only the current immutable state for this checkpoint.
        for key in tuple(_PERMIT_CACHE):
            if key[0]==str(checkpoint):_PERMIT_CACHE.pop(key,None)
        _PERMIT_CACHE[cache_key]=document
        return document
    except (KeyError,OSError,TypeError,ValueError):return {}


def supports(checkpoint,planner,mode,chart_type,difficulty):
    permit=load_checkpoint_permit(checkpoint)
    return bool(permit and same_path(permit.get('planner'),planner) and f'{chart_type}:{mode}:d{difficulty}' in permit.get('capabilities',()))


def write_publication_receipt(output,audio,validation_report,planner,transformer,*,mode,chart_type):
    output=Path(output).resolve();audio=Path(audio).resolve();validation_report=Path(validation_report).resolve()
    report=read(validation_report);digest=sha256(output)
    if (report.get('engine')!='MaiMuriDX' or report.get('passed') is not True or report.get('sha256')!=digest or
            report.get('parse_errors') or report.get('static_count')!=0 or report.get('dynamic_count')!=0):
        raise RuntimeError('最终 maidata 与整谱门禁回执不匹配')
    document={'schema':PUBLICATION_SCHEMA,'created':time.time(),'mode':mode,'chart_type':chart_type,
              'output':str(output),'output_sha256':digest,'audio':str(audio),'audio_sha256':sha256(audio),
              'validation_report':str(validation_report),'validation_sha256':sha256(validation_report),
              'planner':planner,'transformer':transformer}
    if 'game_version' in report:document['game_version']=report['game_version']
    from mct_v4_core import atomic_json
    target=output.parent/'publication-receipt.json';atomic_json(target,document);return target,document


def verify_publication(output):
    output=Path(output).resolve();document=read(output.parent/'publication-receipt.json')
    try:
        audio=Path(document['audio']);report_path=Path(document['validation_report']);report=read(report_path)
        return bool(document.get('schema')==PUBLICATION_SCHEMA and same_path(document['output'],output) and output.is_file() and
                    sha256(output)==document['output_sha256']==report.get('sha256') and audio.is_file() and sha256(audio)==document['audio_sha256'] and
                    report_path.is_file() and sha256(report_path)==document['validation_sha256'] and report.get('engine')=='MaiMuriDX' and
                    document.get('game_version')==report.get('game_version') and
                    report.get('passed') is True and not report.get('parse_errors') and report.get('static_count')==0 and report.get('dynamic_count')==0)
    except (KeyError,OSError,TypeError,ValueError):return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',type=Path,required=True);parser.add_argument('--planner',type=Path,required=True)
    parser.add_argument('--case',action='append',required=True,help='chart_type:mode:difficulty:composition.json');args=parser.parse_args();cases=[]
    for value in args.case:
        chart_type,mode,difficulty,path=value.split(':',3)
        if chart_type not in ('standard','dx') or mode not in ('audio','fit') or not difficulty.isdigit():raise ValueError('case 格式无效')
        cases.append((chart_type,mode,int(difficulty),Path(path)))
    target,document=certify_checkpoint(args.checkpoint,args.planner,cases)
    print(json.dumps({'permit':str(target),'capabilities':document['capabilities']},ensure_ascii=False))


if __name__=='__main__':main()
