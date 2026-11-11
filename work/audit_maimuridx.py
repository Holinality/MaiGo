"""Run the independent MaiMuriDX engine; never substitute local heuristics."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import sys
import hashlib
import utf8_runtime


def audit(file: Path, engine: Path, difficulty: int, *, static_only=False, through_seconds=None) -> dict:
    if not (engine / 'judge.py').is_file():
        raise ValueError('MaiMuriDX engine not found')
    text = file.read_text(encoding='utf-8-sig')
    match = re.search(rf'(?ms)^&inote_{difficulty}=([^&]*)(?=^&|\Z)', text)
    if not match or not match[1].strip():
        raise ValueError('Selected difficulty is empty')
    first_match = re.search(rf'(?m)^&first_{difficulty}=([^\r\n]+)', text)
    if first_match is None:first_match = re.search(r'(?m)^&first=([^\r\n]+)', text)
    first = float(first_match[1]) if first_match else 0.0
    sys.path.insert(0, str(engine.resolve()))
    from core import REPORT_WRITER
    from slides import init
    from majparse import SimaiParser, NoteActionConverter
    from judge import StaticMuriChecker, JudgeManager
    import core, judge
    from strict_policy_v041 import apply_policy
    policy = apply_policy(core, judge)
    REPORT_WRITER.buf = io.StringIO()
    with redirect_stdout(io.StringIO()):
        init()
        try:
            chart = SimaiParser.parse_simai_chart(match[1], first)
        except (ValueError, KeyError, TypeError, IndexError, ZeroDivisionError) as exc:
            return {'engine': 'MaiMuriDX', 'source': 'https://github.com/Minepig/MaiMuriDX',
                    'file': str(file.resolve()), 'difficulty': difficulty, 'notes': 0,
                    'parse_errors': [f'{type(exc).__name__}: {exc}'], 'passed': False,
                    'static_count': None, 'dynamic_count': None,
                    'static_types': {}, 'dynamic_types': {}, 'static': [], 'dynamic': [],
                    'text': REPORT_WRITER.buf.getvalue()}
        parser_log = REPORT_WRITER.buf.getvalue()
        static = StaticMuriChecker.check(chart)
        manager = JudgeManager()
        manager.load_chart(chart, NoteActionConverter.generate_action(chart))
        while (not static_only and (manager.note_pointer < len(chart) or manager.active_notes)
               and (through_seconds is None or (not static and manager.timer < through_seconds*core.JUDGE_TPS))):
            manager.tick(1)
    invalid = [line for line in parser_log.splitlines() if 'invalid' in line.lower()]
    dynamic = manager.muri_record_list
    return {**({'scope':'static-only'} if static_only else {'scope':'prefix','through_seconds':through_seconds} if through_seconds is not None else {}),
            'engine': 'MaiMuriDX', 'source': 'https://github.com/Minepig/MaiMuriDX',
            'file': str(file.resolve()), 'difficulty': difficulty, 'notes': len(chart),
            'sha256': hashlib.sha256(file.read_bytes()).hexdigest(),
            'first_seconds':first, 'safety_policy':policy,
            'parse_errors': invalid, 'static_count': len(static), 'dynamic_count': len(dynamic),
            'static_types': dict(Counter(r['type'] for r in static)),
            'dynamic_types': dict(Counter(r['type'] for r in dynamic)),
            'passed': bool(chart) and not invalid and not static and not dynamic,
            'static': static, 'dynamic': dynamic, 'text': REPORT_WRITER.buf.getvalue()}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--file', required=True, type=Path)
    p.add_argument('--engine', required=True, type=Path)
    p.add_argument('--difficulty', type=int, default=5)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    result = audit(a.file, a.engine, a.difficulty)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('static','dynamic','text')}, ensure_ascii=True))
