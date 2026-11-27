"""Fail-closed independent check before a candidate becomes a deliverable."""
import json
from pathlib import Path
import subprocess
import hashlib
import re
import utf8_runtime


def publish_candidate(text, output, difficulty, config_path, *, schema='v3',contract=None,audio_bar_grid=False):
    output = Path(output)
    candidate = output.with_name(output.stem + '.candidate.txt')
    report = output.with_suffix('.validation.json')
    if any(p.exists() for p in (output, candidate, report)):
        raise FileExistsError('Use a new output directory; existing results are never overwritten')
    output.parent.mkdir(parents=True, exist_ok=True)
    candidate.write_text(text, encoding='utf-8')
    state = {'passed': False, 'playability': 'unverified', 'requested_output': str(output),
             'output': str(candidate), 'report': str(report)}
    try:
        state['failure_kind']='candidate'
        if schema=='v3':
            from chart_schema_v3 import parse_chart
            cells=parse_chart(text,difficulty)
            if contract:
                from fractions import Fraction
                event_times=[Fraction(c['start']) for c in cells if c['objects']]
                if 'event_times' in contract and event_times!=list(map(Fraction,contract['event_times'])):
                    raise ValueError('Fit contract: event times/count changed')
                if not contract.get('min_events',1)<=len(event_times)<=contract.get('max_events',float('inf')):
                    raise ValueError('Musical contract: event count outside requested range')
                if 'audio_seconds' in contract and any(t<0 or t>=Fraction(str(contract['audio_seconds'])) for t in event_times):
                    raise ValueError('Musical contract: event outside audio')
            from chart_text_format import format_chart
            text,format_version=format_chart(text,difficulty,audio_bar_grid=audio_bar_grid)
            candidate.write_text(text,encoding='utf-8')
            state['syntax']='v3-validated'
            state['text_format']=format_version
            state['format_preserved_notes_and_timing']=True
        elif schema!='v2':raise ValueError('Unknown schema')
        if contract and 'game_version' in contract:
            if schema!='v3':
                raise ValueError('目标游戏版本检查需要 V3 谱面语法')
            from mct_game_versions import verify_chart_version
            state['game_version']=verify_chart_version(text,difficulty,contract['game_version'])
        digest=hashlib.sha256(candidate.read_bytes()).hexdigest()
        state['content_sha256']=digest
        state['failure_kind']='infrastructure'
        cfg = json.loads(Path(config_path).read_text(encoding='utf-8'))
        runner = Path(__file__).with_name('audit_maimuridx.py')
        process = subprocess.run([cfg['python'], '-X','utf8',str(runner), '--file', str(candidate),
                                  '--engine', cfg['engine'], '--difficulty', str(difficulty),
                                  '--output', str(report)], capture_output=True, text=True,encoding='utf-8',
                                 timeout=180, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if process.returncode or not report.is_file():
            raise RuntimeError((process.stderr or process.stdout or 'checker produced no report')[-2000:])
        result = json.loads(report.read_text(encoding='utf-8'))
        if result.get('engine') != 'MaiMuriDX' or Path(result['file']).resolve() != candidate.resolve():
            raise RuntimeError('Checker report does not belong to this candidate')
        state.update(static_count=result['static_count'], dynamic_count=result['dynamic_count'],
                     parse_errors=len(result['parse_errors']))
        if result.get('parse_errors'):
            state.update(playability='rejected',passed=False,failure_kind='candidate')
            return state
        if result.get('difficulty')!=difficulty or result.get('sha256')!=digest or hashlib.sha256(candidate.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Checker report difficulty/content mismatch')
        state.update(static_types=result.get('static_types',{}),dynamic_types=result.get('dynamic_types',{}),
                     safety_policy=result.get('safety_policy'),
                     policy='MaiMuriDX strict: zero static/dynamic findings; not a guarantee of playability')
        passed = (result.get('passed') is True and result.get('notes',0)>0 and
                  not result['parse_errors'] and result['static_count']==0 and result['dynamic_count']==0)
        state.update(passed=passed, playability='passed' if passed else 'rejected',failure_kind=None if passed else 'candidate')
        if passed:
            if 'game_version' in state:
                result['game_version']=state['game_version']
                report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            # Path.rename on Windows will not replace an existing destination.
            candidate.rename(output)
            state['output'] = str(output)
    except (OSError, ValueError, ZeroDivisionError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        state['checker_error'] = str(exc)
        if not report.exists():
            report.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    return state
