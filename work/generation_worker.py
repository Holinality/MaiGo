"""Persist the V4 subprocess outcome, including failures before composition."""
import argparse
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
from mct_v4_core import atomic_json
from app_version import VERSION


@contextmanager
def control_lock(path):
    """Serialize GUI requests with the worker's compare-and-resume operation."""
    # Lock a stable sibling because the control file itself is atomically replaced.
    with Path(path).with_suffix('.lock').open('a+b') as stream:
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield  # Closing the handle releases the lock, including on failure.


def control_request(path):
    """Even two identical pause requests are distinct atomic replacements."""
    try:
        with Path(path).open('r', encoding='utf-8') as stream:
            value = json.load(stream)
            info = os.fstat(stream.fileno())
    except FileNotFoundError:
        return None, None  # A running job has no file until the first request.
    except (OSError, ValueError):
        return 'unknown', None
    if not isinstance(value, dict) or value.get('action') not in ('pause', 'run', 'stop'):
        return 'unknown', None
    return value['action'], f'{info.st_dev}:{info.st_ino}:{info.st_ctime_ns}:{info.st_mtime_ns}'


def resume_generation_pause(path, revision, reason):
    if not path or not revision:
        return False
    try:
        with control_lock(path):
            if control_request(path) != ('pause', revision):
                return False
            atomic_json(path, dict(action='run', reason=reason, updated=time.time()))
        return True
    except OSError as exc:
        print(f'无法确认或恢复自动暂停，训练状态请在工作台核对：{exc}', flush=True)
        return False


def failure_detail(output):
    """Keep the actual child exception visible even before composition exists."""
    try:
        with (Path(output).parent/'generation.log').open('rb') as handle:
            handle.seek(0, 2)
            handle.seek(max(0, handle.tell()-16000))
            lines=handle.read().decode('utf-8',errors='replace').splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if re.match(r'^(?:[\w.]+(?:Error|Exception)|ExcludedSyntax):\s*\S',line):
            return line.strip()
    return None


def outcome(output, code):
    output=Path(output)
    try:report=json.loads((output.parent/'composition.json').read_text(encoding='utf-8'))
    except (OSError,ValueError):report={}
    audio=Path(report.get('audio',''))
    complete=code==0 and report.get('passed') is True and output.is_file() and audio.is_file()
    if report.get('version') in ('0.4.0','0.4.1','0.4.3','0.5.0',VERSION):
        from generation_permits import verify_publication
        complete=complete and verify_publication(output)
    state='completed' if complete else 'rejected' if code==2 and report.get('passed') is False else 'failed'
    reason=report.get('reason')
    attempts=report.get('attempts',[])
    if attempts:
        last=attempts[-1]
        detail=last.get('error') or last.get('gate',{}).get('checker_error')
        if detail:
            reason=(reason+'；具体原因：' if reason else '')+str(detail)
        elif last.get('quality',{}).get('issues'):
            quality=last['quality']
            if any(i.get('type')=='RepairCompositionDrift' for i in quality['issues']):
                reason=(reason+'；' if reason else '')+f"滑轨数量 {quality['metrics']['slides']}，至少需要 {quality['minimum_retained_slides']}"
    return dict(state=state,exit_code=code,output=str(output),updated=time.time(),
        error=None if complete else reason or failure_detail(output) or '生成进程失败、输出包不完整或发布回执不匹配，请查看本次 generation.log',
        report=str(output.parent/'composition.json') if report else None)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--resume-control',type=Path)
    parser.add_argument('--resume-revision')
    parser.add_argument('command',nargs=argparse.REMAINDER)
    args=parser.parse_args();command=args.command
    if command and command[0]=='--':command=command[1:]
    if not command:parser.error('缺少生成命令')
    path=args.output.parent/'generation-result.json'
    # Older dashboards only supplied a path. Pin that request before launching
    # the child so a later manual pause cannot be mistaken for it.
    if args.resume_control and args.resume_revision is None:
        action, revision = control_request(args.resume_control)
        args.resume_revision = revision if action == 'pause' else None
    try:
        child=subprocess.Popen(command,stdout=sys.stdout,stderr=sys.stderr,stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        code=child.wait();sys.stdout.flush();result=outcome(args.output,code)
    except Exception as exc:
        result=dict(state='failed',exit_code=None,error=str(exc),updated=time.time())
    if args.resume_control:
        result['training_resumed'] = resume_generation_pause(
            args.resume_control, args.resume_revision, 'baseline_generation_finished')
    atomic_json(path,result)
    print(json.dumps(dict(stage='generation_result',**result),ensure_ascii=False),flush=True)
    raise SystemExit(0 if result['state']=='completed' else 1)


if __name__=='__main__':main()
