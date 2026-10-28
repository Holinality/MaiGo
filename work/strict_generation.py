"""Bounded regeneration with explicit failure feedback and no relaxed gate."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from quality_gate import publish_candidate
from v3_worker import atomic

def generate_with_retry(generate,output,difficulty,config_path,*,attempts=3,schema='v3',contract=None,quality_check=None):
    """generate(attempt_number, feedback) must return a freshly sampled chart.

    The callback receives exact checker findings. Infrastructure failures stop
    immediately; a repeated identical rejected candidate is not sampled forever.
    """
    if not isinstance(attempts,int) or not 1<=attempts<=5:raise ValueError('attempts must be 1..5')
    output=Path(output)
    root=output.with_name(output.stem+'.attempts')
    if output.exists() or root.exists():raise FileExistsError('Use a new output path')
    root.mkdir(parents=True)
    history=[];feedback=[];seen=set();counts=Counter()
    for attempt in range(1,attempts+1):
        directory=root/f'{attempt:02d}';directory.mkdir()
        try:text=generate(attempt,feedback)
        except ValueError as exc:
            feedback=[dict(type='Generation',detail=str(exc))];counts['Generation']+=1
            history.append(dict(attempt=attempt,passed=False,generation_error=str(exc)))
            atomic(root/'summary.json',dict(passed=False,attempts=history,reasons=dict(counts)))
            continue
        except Exception as exc:
            history.append(dict(attempt=attempt,passed=False,generation_error=str(exc)));break
        fingerprint=hashlib.sha256(text.encode('utf-8')).hexdigest()
        if fingerprint in seen:
            history.append(dict(attempt=attempt,passed=False,reason='identical rejected candidate'));break
        seen.add(fingerprint)
        state=publish_candidate(text,directory/'maidata.txt',difficulty,config_path,schema=schema,contract=contract)
        if state.get('passed') and quality_check:
            quality=list(quality_check(text))
            if quality:state.update(passed=False,playability='rejected',failure_kind='candidate',quality_findings=quality)
        history.append(dict(attempt=attempt,**state))
        report_path=Path(state['report'])
        report=json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
        feedback=list(report.get('static',[]))+list(report.get('dynamic',[]))
        feedback.extend(dict(type='Syntax',detail=message) for message in report.get('parse_errors',[]))
        feedback.extend(state.get('quality_findings',[]))
        if state.get('checker_error'):feedback.append(dict(type='GateError',detail=state['checker_error']))
        for item in feedback:counts[item.get('type','unknown')]+=1
        atomic(root/'summary.json',dict(passed=False,attempts=history,reasons=dict(counts)))
        if state['passed']:
            # Exclusive destination creation, never overwrite an existing chart.
            with Path(state['output']).open('rb') as source,output.open('xb') as dest:shutil.copyfileobj(source,dest)
            result=dict(passed=True,output=str(output),attempts=history,reasons=dict(counts))
            atomic(root/'summary.json',result);return result
        if state.get('failure_kind')=='infrastructure':break
    result=dict(passed=False,output=None,attempts=history,reasons=dict(counts))
    atomic(root/'summary.json',result);return result
