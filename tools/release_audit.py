"""Audit exactly staged Git files; never print matching secret values."""
from pathlib import Path
import hashlib,json,re,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]

def audit():
    process=subprocess.run(['git','-C',str(ROOT),'ls-files','--stage','-z'],capture_output=True,check=True)
    entries=[]
    for row in process.stdout.decode('utf-8').split('\0'):
        if not row:continue
        header,name=row.split('\t',1);mode,oid,stage=header.split()
        if stage!='0':raise ValueError('Unmerged Git index')
        entries.append((name,oid))
    blobs=subprocess.run(['git','-C',str(ROOT),'cat-file','--batch'],input=('\n'.join(oid for _,oid in entries)+'\n').encode(),capture_output=True,check=True).stdout
    files=[];cursor=0
    for name,oid in entries:
        end=blobs.index(b'\n',cursor);header=blobs[cursor:end].decode().split();size=int(header[2]);cursor=end+1
        if header[:2]!=[oid,'blob']:raise ValueError('Unexpected Git object')
        files.append((name,blobs[cursor:cursor+size]));cursor+=size+1
    problems=[];models=[];total=0
    included={name for name,_ in files}
    for name in ('OverrideLexer.py','OverrideParser.py','OverrideParserListener.py','OverrideParserVisitor.py'):
        required='work/vendor-structure/hydra/grammar/gen/'+name
        if required not in included:problems.append(dict(path=required,kind='missing-structure-parser'))
    patterns=[r'github_pat_[A-Za-z0-9_]{20,}',r'gh[pousr]_[A-Za-z0-9]{20,}',r'-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----',
              r'(?i)[A-Z]:[/\\]+Users[/\\]+[A-Za-z0-9_~.-]+',r'Tencent Files[/\\]+\d+',r'192\.168\.\d+\.\d+']
    for rel,content in files:
        file=Path(rel);size=len(content);total+=size
        if size>95*1024**2:problems.append(dict(path=rel,kind='large-git-file'))
        if file.suffix in ('.mp3','.wav','.flac','.mp4','.npy','.npz','.sqlite','.zip','.pyd','.dll','.exe'):problems.append(dict(path=rel,kind='forbidden-runtime-or-data'))
        if file.suffix in ('.pt','.pth','.th'):models.append(rel)
        if file.suffix in ('.py','.md','.qml','.html','.json','.ps1','.cmd','.yml'):
            text=content.decode('utf-8-sig')
            for index,pattern in enumerate(patterns):
                allow=(index==3 and rel=='work/vendor-structure/huggingface_hub/commands/scan_cache.py')
                if re.search(pattern,text) and not allow:problems.append(dict(path=rel,kind='private-data-or-secret-pattern',pattern=index))
    if models!=['models/baseline/planner.pt']:problems.append(dict(kind='unexpected-model-inventory',models=models))
    result=dict(passed=not problems,staged_files=len(files),staged_bytes=total,models=models,problems=problems,
                scope='staged files only; pattern scan is not a proof of absence')
    return result

if __name__=='__main__':
    result=audit();print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['passed'] else 1)
