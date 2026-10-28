"""Verify and import only the baseline inference library, never training data."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,shutil,tempfile,zipfile
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def import_assets(archive):
    expected=json.loads((ROOT/'models/baseline/library.json').read_text(encoding='utf-8'))
    if sha(archive)!=expected['archive_sha256']:raise ValueError('资源包 SHA256 不匹配；拒绝导入')
    dest=ROOT/'assets/configuration-bank'
    if dest.exists() and any(dest.iterdir()):
        if all((dest/r['path']).is_file() and sha(dest/r['path'])==r['sha256'] for r in expected['files']):return dest
        raise FileExistsError('配置库非空且不匹配，不覆盖旧配置库')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage=Path(tmp)/'library';stage.mkdir()
        with zipfile.ZipFile(archive) as z:
            names={r['path'] for r in expected['files']}
            if set(z.namelist())!=names:raise ValueError('资源包文件清单不匹配')
            for name in names:
                path=PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or len(path.parts)!=1:raise ValueError('不安全的资源路径')
                if z.getinfo(name).file_size>3*1024**3:raise ValueError('资源文件过大')
                with z.open(name) as source,(stage/name).open('wb') as target:shutil.copyfileobj(source,target)
        for r in expected['files']:
            if sha(stage/r['path'])!=r['sha256']:raise ValueError('资源内容摘要不匹配')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            if any(dest.iterdir()):raise FileExistsError(dest)
            dest.rmdir()  # Empty package-owned target only.
        stage.rename(dest)
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);args=p.parse_args();print(import_assets(args.archive))
