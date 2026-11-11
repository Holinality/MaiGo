"""Private JSONL worker using the configured checker interpreter, without torch."""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from audit_maimuridx import audit


def main():
    p=argparse.ArgumentParser();p.add_argument('--engine',type=Path,required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory(prefix='mct-planning-') as folder:
        candidate=Path(folder)/'candidate.txt'
        for line in sys.stdin:
            request=json.loads(line)
            try:
                candidate.write_bytes(request['text'].encode('utf-8'))
                with contextlib.redirect_stdout(io.StringIO()):
                    report=audit(candidate,a.engine,request['difficulty'],static_only=request['mode']=='static',
                        through_seconds=request.get('through_seconds') if request['mode']=='prefix' else None)
                # Reports are scoped and bound to the actual bytes, never permits.
                result=dict(id=request['id'],mode=request['mode'],difficulty=report['difficulty'],notes=report['notes'],sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                    passed=report['passed'],static_count=report['static_count'],dynamic_count=report['dynamic_count'],
                    static_types=report['static_types'],dynamic_types=report['dynamic_types'],parse_errors=report['parse_errors'])
            except Exception as exc:
                result=dict(id=request['id'],error=f'{type(exc).__name__}: {exc}')
            print(json.dumps(result,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
