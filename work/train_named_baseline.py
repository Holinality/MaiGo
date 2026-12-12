"""Full-data named-model training, held-out comparison and guarded promotion.

Runs as a local background process. A completed training job alone never changes
the default model. All evaluation artifacts live outside training feedback.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
from v3_worker import atomic


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def validate_training_config(config):
    """Never silently reinterpret a prepared/resumable job after a code update."""
    from context_objective_version import OBJECTIVE_VERSION
    if config.get('model_name')!='Anon' or config.get('init_checkpoint') is None or config.get('resume'):
        raise ValueError('Expected a fresh Anon fine-tuning job initialized from existing weights')
    if config.get('objective_version') != OBJECTIVE_VERSION:
        raise ValueError('Anon job uses an older training objective. Prepare a new fine-tuning job with '
                         + OBJECTIVE_VERSION + '; keep the existing checkpoint and job records intact.')


def evaluation_command(checkpoint, config, output, audio_policy):
    if not audio_policy:
        raise ValueError('Candidate checkpoint is missing its audio padding policy')
    return [ROOT/'work/baseline_evaluation.py','--checkpoint',checkpoint,
            '--cache',config['cache'],'--catalog-audit',config['catalog_audit'],
            '--output',output,'--split','test','--batch-size','4','--num-workers','4',
            '--audio-padding-policy',audio_policy]


def stage(job, state, **values):
    data=dict(schema='maigo-baseline-pipeline-1',model_name='Anon',state=state,
              updated=time.time(),**values)
    atomic(job/'pipeline.json',data)
    print(json.dumps(data,ensure_ascii=False),flush=True)


def _control_action(job):
    try:return read(job/'control.json').get('action','run')
    except (OSError,ValueError):return 'run'


def _evaluation_state(job, paused):
    path=job/'progress.json'
    try:data=read(path)
    except (OSError,ValueError):data={}
    atomic(path,{**data,'state':'paused' if paused else 'running',
                 'stage':'baseline_evaluation','updated':time.time()})


def _pause_tree(child):
    import psutil
    owned=[]
    try:
        parent=psutil.Process(child.pid)
        parent.suspend()
        owned.append((parent.pid,parent.create_time()))
        for process in parent.children(recursive=True):
            try:
                process.suspend();owned.append((process.pid,process.create_time()))
            except psutil.NoSuchProcess:pass
    except psutil.NoSuchProcess:pass
    except psutil.Error:
        _resume_tree(owned)
        raise
    return owned


def _resume_tree(owned):
    import psutil
    for pid,created in reversed(owned):
        try:
            process=psutil.Process(pid)
            if abs(process.create_time()-created)<.001:process.resume()
        except psutil.NoSuchProcess:pass


def _stop_tree(child):
    import psutil
    try:
        parent=psutil.Process(child.pid)
        family=parent.children(recursive=True)+[parent]
        for process in family:
            try:process.terminate()
            except psutil.NoSuchProcess:pass
        _,alive=psutil.wait_procs(family,timeout=3)
        for process in alive:
            try:process.kill()
            except psutil.NoSuchProcess:pass
    except psutil.NoSuchProcess:pass
    child.wait(timeout=10)


def command(job, args, log, *, timeout=None, training=False):
    if not training:
        while _control_action(job)=='pause':
            _evaluation_state(job,True);time.sleep(.2)
        if _control_action(job)=='stop':raise InterruptedError('Stopped before evaluation launch')
        _evaluation_state(job,False)
    flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
    with Path(log).open('a',encoding='utf-8') as stream:
        child=subprocess.Popen([sys.executable,'-X','utf8','-u',*map(str,args)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
            creationflags=flags)
    start=time.monotonic()
    paused=[];paused_at=None;paused_seconds=0.
    try:
        while child.poll() is None:
            action=_control_action(job) if not training else 'run'
            if action=='stop':
                _resume_tree(paused);paused=[]
                _stop_tree(child)
                raise InterruptedError('Stopped before baseline promotion')
            if action=='pause':
                if paused_at is None:
                    paused=_pause_tree(child);paused_at=time.monotonic()
                _evaluation_state(job,True);time.sleep(.2);continue
            if paused_at is not None:
                _resume_tree(paused);paused=[]
                paused_seconds+=time.monotonic()-paused_at;paused_at=None
                _evaluation_state(job,False)
            if timeout is not None and time.monotonic()-start-paused_seconds>timeout:
                _stop_tree(child)
                raise TimeoutError('Evaluation process exceeded its time budget')
            time.sleep(1)
    finally:
        if paused:_resume_tree(paused)
    if child.returncode:
        raise RuntimeError(f'Process failed ({child.returncode}); see {log}')


def chart_summary(path):
    from generation_permits import verify_publication
    data=read(path)
    if not data.get('passed') or not data.get('quality',{}).get('passed'):
        raise ValueError(f'Chart generation did not pass: {path}')
    if not verify_publication(data['output']):
        raise ValueError(f'Chart publication receipt is invalid: {path}')
    score=data['chart_score']
    play=score['playability']
    if play.get('state')!='passed' or any(play.get(k)!=0 for k in ('static_count','dynamic_count','parse_errors')):
        raise ValueError(f'Independent checker did not pass: {path}')
    human=score['dimensions']['human_likeness']['dimensions']
    result={k:float(score[k]) for k in ('score','technical_score','human_score')}
    for key in ('phrase_flow','hand_ergonomics','emotional_contour'):
        result[key]=float(human[key]['score'])
    result['onset_alignment']=float(score['dimensions']['onset_alignment']['score'])
    result['configuration_variety']=float(score['dimensions']['configuration_variety']['score'])
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError('Non-finite chart comparison metric')
    return result


def validate_generation_cases(manifest):
    cases=manifest['cases']
    if manifest.get('split')!='test' or len(cases)<12 or len({x['audio_sha256'] for x in cases})<6:
        raise ValueError('Baseline generation comparison requires six held-out songs and 12 paired cases')
    seen={(x['chart_type'],x['mode']) for x in cases}
    if not {('standard','fit'),('standard','audio'),('dx','fit'),('dx','audio')}<=seen:
        raise ValueError('Missing required SD/DX Audio/Fit coverage')
    ids=[row.get('id') for row in cases]
    if (any(not isinstance(value,str) or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}',value) is None for value in ids)
            or len(set(ids))!=len(ids)):
        raise ValueError('Generation case IDs must be unique single path components')
    splits={};fit_sources=set()
    with (Path(manifest['cache'])/'index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            splits.setdefault(row['audio_sha256'],set()).add(row['split'])
            if row['split']=='test':
                fit_sources.add((row['audio_sha256'],str(Path(row['chart']).resolve()).casefold(),int(row['difficulty'])))
    for case in cases:
        if splits.get(case['audio_sha256'])!={'test'} or digest(case['audio'])!=case['audio_sha256']:
            raise ValueError('Generation case is not bound to the held-out test audio')
        if case['mode']=='fit' and (case['audio_sha256'],str(Path(case['source']).resolve()).casefold(),case['difficulty']) not in fit_sources:
            raise ValueError('Fit source and difficulty must match the same held-out test audio')
    return cases


def generation_comparison(job, candidate, baseline, manifest):
    from generation_permits import sha256
    cases=validate_generation_cases(manifest)
    rows=[]
    for case in cases:
        summaries={}
        outputs={}
        for variant in ('baseline','candidate'):
            evaluation_root=(job/'evaluation'/'generation').resolve()
            destination=(evaluation_root/case['id']/variant/'maidata.txt').resolve()
            if not destination.is_relative_to(evaluation_root):
                raise ValueError('Generation case escaped its evaluation directory')
            composition=destination.parent/'composition.json'
            args=[ROOT/'work/generate_mct_v4.py','--checkpoint',baseline,
                  '--audio',case['audio'],'--mode',case['mode'],
                  '--difficulty',case['difficulty'],'--level',case['level'],
                  '--seed',case['seed'],'--output',destination,'--device','cuda',
                  '--prefix-workers','4','--chart-type',case['chart_type'],
                  '--planning-mode','accent-first']
            if case['mode']=='fit':
                # Preserve source BPM changes and per-difficulty timing.
                args+=['--source',case['source']]
            else:
                args+=['--bpm',case['bpm'],'--offset',case['offset']]
            if case.get('sections'):args+=['--sections',case['sections']]
            if variant=='candidate':args+=['--transformer-checkpoint',candidate]
            destination.parent.mkdir(parents=True,exist_ok=True)
            stage(job,'generation_comparison',case=case['id'],variant=variant,
                  completed=len(rows),total=len(cases))
            # Always generate fresh output with the same audio, seed and params.
            command(job,args,destination.parent/'console.log',timeout=3600)
            summaries[variant]=chart_summary(composition)
            outputs[variant]=str(composition)
        rows.append(dict(sample_key=case['id'],chart_type=case['chart_type'],mode=case['mode'],
                         audio_sha256=case['audio_sha256'],passed=True,
                         baseline=summaries['baseline'],candidate=summaries['candidate'],
                         compositions=outputs))
        atomic(job/'evaluation'/'generation-progress.json',dict(cases=rows))
    means={variant:{key:statistics.mean(row[variant][key] for row in rows)
                    for key in rows[0][variant]} for variant in ('baseline','candidate')}
    reasons=[]
    if means['candidate']['human_score']<means['baseline']['human_score']+1:
        reasons.append('Mean human-likeness score must improve by at least one point')
    for key,tolerance in [('score',0),('technical_score',1),('onset_alignment',2),
                          ('phrase_flow',2),('hand_ergonomics',2),
                          ('emotional_contour',2),('configuration_variety',3)]:
        if means['candidate'][key]<means['baseline'][key]-tolerance:
            reasons.append(f'{key} regressed beyond tolerance')
    if any(row['candidate']['human_score']<row['baseline']['human_score']-8 for row in rows):
        reasons.append('An individual song regressed by more than eight human-likeness points')
    return dict(schema='maigo-generation-comparison-1',passed=not reasons,reasons=reasons,
                candidate_checkpoint=str(candidate),candidate_sha256=sha256(candidate),
                baseline_checkpoint=str(baseline),baseline_sha256=sha256(baseline),
                cases=rows,means=means,
                scope='Heuristic scores and independent playability checks; human playtesting is still needed.')


def run(job):
    import psutil
    from baseline_evaluation import compare_heldout,build_comparison_report
    from checkpoint_store import best
    from model_registry import register_candidate,promote
    job=job.resolve()
    config=read(job/'config.json')
    validate_training_config(config)
    schema=read(Path(config['cache'])/'schema.json')
    if (schema.get('complete') is not True or schema.get('limited_build') or
            config.get('diagnostic_only') or not schema.get('windows') or
            any(schema.get('splits',{}).get(key,0)<=0 for key in ('train','validation','test'))):
        raise ValueError('Named baselines require a complete cache with train/validation/test splits; diagnostic caches are excluded')
    manifest=read(job/'generation-cases.json')
    result=read(job/'result.json') if (job/'result.json').exists() else {}
    if result.get('state')!='complete':
        stage(job,'training',epochs=config['epochs'],initialized_from=config['init_checkpoint'])
        command(job,[ROOT/'work/mct_v4_worker.py','--job',job],job/'console.log',training=True)
        result=read(job/'result.json')
    if result.get('state')!='complete':
        raise RuntimeError('Training stopped before completing; no baseline was replaced')
    atomic(ROOT/'output-mct-v4/active.json',dict(pid=os.getpid(),
        created=psutil.Process().create_time(),folder=str(job)))
    candidate=Path(best(job)['checkpoint'])
    revision=config['model_revision']
    register_candidate(ROOT,'Anon',candidate,model_family='Anon',revision=revision,
                       metadata={'initialized_from':config['init_checkpoint'],'training_job':str(job)})
    evaluation=job/'evaluation';evaluation.mkdir(exist_ok=True)
    stage(job,'heldout_evaluation',candidate_checkpoint=str(candidate))
    # The new MERT frontend fixes batch-padding normalization. Compare old and
    # new weights under this same deployed policy, while each evaluation also
    # records the checkpoint's native policy separately for provenance.
    audio_policy=read(candidate.with_suffix('.json')).get('audio_padding_policy')
    for label,path in [('initial',Path(config['init_checkpoint'])),('candidate',candidate)]:
        args=evaluation_command(path,config,evaluation/(label+'-test.json'),audio_policy)
        command(job,args,evaluation/(label+'-test.log'),timeout=14400)
    initial=read(evaluation/'initial-test.json');trained=read(evaluation/'candidate-test.json')
    heldout=compare_heldout(initial,trained)
    atomic(evaluation/'heldout-comparison.json',heldout)
    if not heldout.get('passed'):
        stage(job,'not_promoted',reason='Held-out quality did not improve enough',heldout=heldout)
        return
    baseline=Path(read(job/'baseline-plan.json')['baseline_checkpoint'])
    generation=generation_comparison(job,candidate,baseline,manifest)
    atomic(evaluation/'generation-comparison.json',generation)
    report=build_comparison_report(initial,trained,generation,baseline_checkpoint=baseline)
    atomic(evaluation/'comparison.json',report)
    if not report.get('passed'):
        stage(job,'not_promoted',reason='Generation comparison gate did not pass',report=str(evaluation/'comparison.json'))
        return
    entry=promote(ROOT,'Anon',evaluation/'comparison.json',revision=revision)
    stage(job,'promoted',candidate_checkpoint=str(candidate),report=str(evaluation/'comparison.json'),model=entry)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',required=True,type=Path)
    a=p.parse_args()
    try:run(a.job)
    except Exception as exc:
        traceback.print_exc()
        stage(a.job,'failed',error=str(exc),default_unchanged=True)
        raise SystemExit(1)


if __name__=='__main__':main()
