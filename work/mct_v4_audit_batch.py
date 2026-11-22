"""Run actual MaiMuriDX labels in its own dependency environment."""
import argparse
import json
from pathlib import Path
from audit_maimuridx import audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--jobs', type=Path, required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    jobs = json.loads(a.jobs.read_text(encoding='utf-8'))
    with a.output.open('x', encoding='utf-8') as out:
        for index, job in enumerate(jobs):
            # Geometry tables belong to this one native engine process.
            # The parser, report buffer and JudgeManager reset per candidate.
            report = audit(Path(job['file']), a.engine, job['difficulty'], initialize_tables=index==0)
            out.write(json.dumps(dict(index=index, **report),ensure_ascii=False)+'\n')
            out.flush()
            print(json.dumps(dict(stage='muri_labels',batch=index+1,batches=len(jobs))),flush=True)


if __name__ == '__main__':
    main()
