"""Create independent editable quality weights from an existing cache."""
import argparse
import json
from pathlib import Path
from v3_worker import atomic

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise ValueError('标注文件已存在，不覆盖')
    rows={}
    with (args.cache/'index.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);key=(row['chart'],row['difficulty'])
            rows[key]=dict(chart=row['chart'],difficulty=row['difficulty'],cache_plan_sha256=Path(row['plan_file']).name.split('.',1)[0],weight=1.)
    atomic(args.output,dict(schema='mct-quality-v1',charts=list(rows.values())))
    print(json.dumps(dict(output=str(args.output),charts=len(rows)),ensure_ascii=False))
if __name__=='__main__':main()
