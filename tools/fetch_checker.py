"""Fetch checker source only, not the upstream media archive, at a fixed commit."""
from pathlib import Path,PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import base64,hashlib,json,tempfile,urllib.request,sys,time
if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
REVISION='0ebab7ff6853a159ef6af76d9e3c43b23157bb5e'
API=f'https://api.github.com/repos/Minepig/MaiMuriDX/git/trees/{REVISION}?recursive=1'

def get(url):
    request=urllib.request.Request(url,headers={'User-Agent':'MCT-dependency-setup'})
    with urllib.request.urlopen(request,timeout=20) as response:data=response.read(2*1024**2+1)
    if len(data)>2*1024**2:raise ValueError('Upstream source file too large')
    return data

def ensure_checker():
    dest=ROOT/'work/checker';record=dest/'UPSTREAM.json'
    if record.exists():
        value=json.loads(record.read_text(encoding='utf-8'))
        if value['revision']!=REVISION:raise ValueError('检查器提交不匹配，请使用新的空目录')
        for name,digest in value['files'].items():
            if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:raise ValueError('检查器文件已改变：'+name)
        if value.get('layout_version')==2:return dest
    if dest.exists() and any(dest.iterdir()) and not record.exists():raise FileExistsError('检查器目录非空，不覆盖已有文件')
    tree=json.loads(get(API))['tree']
    items=[r for r in tree if r['type']=='blob' and (r['path'].endswith('.py') or r['path'] in ('README.md','pyproject.toml') or PurePosixPath(r['path']).name.startswith(('LICENSE','LICENCE')))]
    if not {'core.py','judge.py','majparse.py','slides.py'}.issubset({r['path'] for r in items}):raise ValueError('上游源码清单不完整')
    def download(row):
        name=row['path']
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name or any(p.startswith('.') for p in path.parts):raise ValueError('Unsafe source filename')
        cache=ROOT/'.runtime/dependencies/checker'/REVISION/name
        if cache.is_file():data=cache.read_bytes()
        else:
            value=json.loads(get(f"https://api.github.com/repos/Minepig/MaiMuriDX/git/blobs/{row['sha']}"))
            if value.get('encoding')!='base64':raise ValueError('Unexpected Git blob encoding')
            data=base64.b64decode(value['content'])
        blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if blob!=row['sha']:raise ValueError('Upstream Git blob mismatch: '+name)
        cache.parent.mkdir(parents=True,exist_ok=True);cache.write_bytes(data)
        print('已获取并校验 '+name,flush=True)
        return name,data
    with ThreadPoolExecutor(max_workers=4) as pool:files=dict(pool.map(download,items))
    with tempfile.TemporaryDirectory(dir=ROOT/'work') as tmp:
        stage=Path(tmp)/'checker';stage.mkdir()
        for name,data in files.items():
            target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        info=dict(source='https://github.com/Minepig/MaiMuriDX',revision=REVISION,layout_version=2,files={n:hashlib.sha256(d).hexdigest() for n,d in files.items()})
        (stage/'UPSTREAM.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
        if dest.exists():
            if not dest.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Unsafe checker target')
            if record.exists():
                backup=ROOT/'.runtime/dependency-backups'/('checker-'+str(time.time_ns()));backup.parent.mkdir(parents=True,exist_ok=True)
                dest.rename(backup)
            else:dest.rmdir()
        stage.rename(dest)
    return dest

if __name__=='__main__':print(ensure_checker())
