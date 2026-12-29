"""Build, train and export an isolated whole-song DX candidate.

Use separate processes so Demucs, MERT and the frozen base release their
memory before the next stage. Never update the dashboard's active job.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def run(args):
    scripts = Path(__file__).resolve().parent
    root = args.out.resolve()
    if not args.base.is_file() or not args.base.with_suffix('.json').is_file():
        raise ValueError('需要完整的双流训练检查点和对应的 JSON 记录')
    if args.features and (args.prior_cache or args.prior_features or args.catalog or args.local_levels):
        raise ValueError('直接复用特征时无需合并曲库或选择定数目录')
    if args.source and not args.source.is_dir():
        raise NotADirectoryError(args.source)
    for file in [args.features, args.prior_features]:
        if file and not file.is_file():
            raise FileNotFoundError(file)
    if min(args.batch_size, args.epochs, args.patience) < 1 or not 0 < args.lr < 1:
        raise ValueError('训练参数无效')
    root.mkdir(parents=True, exist_ok=False)
    timings = {}

    def stage(script, *items):
        command = [sys.executable, '-B', '-X', 'utf8', '-u', str(scripts/(script+'.py'))]
        for flag, value in items:
            if value is True:
                command.append('--'+flag)
            elif value is not None and value is not False:
                command.extend(['--'+flag, str(value)])
        print(script, flush=True)
        start = time.monotonic()
        subprocess.run(command, check=True)
        timings[script] = round(time.monotonic()-start, 3)
        (root/'timing.json').write_text(json.dumps(timings, indent=2), encoding='utf8')

    features = args.features
    device = None if args.device == 'auto' else args.device
    if args.source:
        cache = root/'cache'
        features = root/'features.pt'
        stage('build_song_cache', ('source',args.source), ('cache',cache),
              ('prior-cache',args.prior_cache), ('catalog',args.catalog), ('local-levels',args.local_levels), ('device',device))
        stage('prepare_song_features', ('base',args.base), ('cache',cache), ('out',features),
              ('prior-features',args.prior_features), ('device',device))
    stage('train_song_planner', ('features',features), ('out',root/'planner'),
          ('epochs',args.epochs), ('batch-size',args.batch_size), ('engine',args.engine),
          ('lr',args.lr), ('seed',args.seed), ('patience',args.patience), ('device',device))
    stage('song_checkpoint', ('base',args.base), ('head',root/'planner/best.pt'),
          ('out',root/'checkpoint-AnonSong.pt'))
    print(json.dumps(timings, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True, help='New directory')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--source', type=Path, help='New DX songs only')
    src.add_argument('--features', type=Path, help='Previously prepared features')
    levels = p.add_mutually_exclusive_group()
    levels.add_argument('--catalog', type=Path)
    levels.add_argument('--local-levels', action='store_true', help='Use approximate local chart levels only')
    for name in ('prior-cache', 'prior-features'):
        p.add_argument('--'+name, type=Path)
    p.add_argument('--device', choices=('cpu','cuda','auto'), default='auto')
    p.add_argument('--engine', choices=('fast','classic'), default='fast')
    p.add_argument('--epochs', type=int, default=18)
    p.add_argument('--patience', type=int, default=4)
    p.add_argument('--lr', type=float, default=.0005)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())


if __name__ == '__main__':
    main()
