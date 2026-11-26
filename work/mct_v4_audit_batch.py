"""Run actual MaiMuriDX labels in its own dependency environment."""
import argparse
import json
from pathlib import Path
import time
from audit_maimuridx import audit


def static_only(report):
    """Shape a static rejection like an audit report without running dynamics."""
    return dict(
        notes=int(report.get('notes', 0) or 0),
        passed=False,
        static_count=int(report.get('static_count', 0) or 0),
        static_types=report.get('static_types', {}),
        dynamic_count=0,
        dynamic_types={},
        parse_errors=report.get('parse_errors', []),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    jobs = json.loads(a.jobs.read_text(encoding='utf-8'))
    kernels = {}
    audit_initialized = False
    full_checks = 0
    static_rejected = 0
    started = time.perf_counter()
    with a.output.open('x', encoding='utf-8') as out:
        for sequence, job in enumerate(jobs):
            index = int(job.get('index', sequence))
            # The native static mask catches most impossible single-segment
            # candidates before the much more expensive dynamic audit.
            difficulty = int(job['difficulty'])
            if difficulty not in kernels:
                from mct_harness.native_state import NativeStateKernel
                kernels[difficulty] = NativeStateKernel(a.engine, difficulty)
            text = Path(job['file']).read_text(encoding='utf-8')
            try:
                static = kernels[difficulty].static(text)
            except Exception as exc:
                static = dict(passed=False, notes=0, static_count=0,
                              static_types={}, parse_errors=[f'{type(exc).__name__}: {exc}'])
            if not static.get('passed'):
                report = static_only(static)
                static_rejected += 1
            else:
                # Geometry tables belong to this native engine process. The
                # full audit remains authoritative for dynamic constraints.
                report = audit(Path(job['file']), a.engine, difficulty,
                               initialize_tables=not audit_initialized)
                audit_initialized = True
                full_checks += 1
            out.write(json.dumps(dict(index=index, **report),ensure_ascii=False)+'\n')
            out.flush()
            print(json.dumps(dict(stage='muri_labels',batch=sequence+1,batches=len(jobs))),flush=True)
    print(json.dumps(dict(stage='muri_prefilter',static_rejected=static_rejected,
                          full_checks=full_checks,seconds=time.perf_counter()-started)),flush=True)


if __name__ == '__main__':
    main()
