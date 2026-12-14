"""Machine-local wiring; never mutate the versioned baseline checkpoint."""
from pathlib import Path
import hashlib,json,os,sys,urllib.request
ROOT=Path(__file__).resolve().parents[1]

def configure_fonts():
    from PySide6.QtGui import QFontDatabase,QFont
    # Register installed Windows fonts explicitly; offscreen/plugin font
    # discovery can otherwise produce tofu even while QML loads successfully.
    fonts=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    for name in ('msyh.ttc','segoeui.ttf'):
        path=fonts/name
        if path.is_file():QFontDatabase.addApplicationFont(str(path))
    QFont.insertSubstitutions('Microsoft YaHei UI',['Microsoft YaHei','Noto Sans CJK SC','Segoe UI'])
    return QFontDatabase.families()

def atomic(path,value):
    from v3_worker import atomic as save
    save(path,value)

def initialize():
    os.environ['TORCH_HOME']=str(ROOT/'.runtime/torch')
    os.environ.setdefault('HF_HOME',str(ROOT/'.runtime/huggingface'))
    tools=str(ROOT/'.runtime/tools')
    if tools not in os.environ.get('PATH','').split(os.pathsep):os.environ['PATH']=tools+os.pathsep+os.environ.get('PATH','')
    config=ROOT/'work/muri-checker.json'
    value=dict(python=str(Path(sys.executable).with_name('python.exe')),engine=str(ROOT/'work/checker'))
    if not config.exists() or json.loads(config.read_text(encoding='utf-8'))!=value:atomic(config,value)
    marker=ROOT/'.runtime/baseline-binding.json';bank=ROOT/'assets/configuration-bank'
    if not (bank/'manifest.json').is_file() or not (bank/'phrases.sqlite').is_file():return
    library=json.loads((ROOT/'models/baseline/library.json').read_text(encoding='utf-8'))
    expected=next(r for r in library['files'] if r['path']=='manifest.json')
    if hashlib.sha256((bank/'manifest.json').read_bytes()).hexdigest()!=expected['sha256']:
        raise ValueError('配置数据库不属于此基线发布版，请使用配套推理资源包')
    model=ROOT/'models/baseline/planner.pt';info=json.loads(model.with_suffix('.json').read_text(encoding='utf-8'))
    if hashlib.sha256(model.read_bytes()).hexdigest()!=info['checkpoint_sha256']:raise ValueError('基线模型摘要不匹配')
    destination=ROOT/'output-mct-v4/release-baseline'
    binding=dict(root=str(ROOT),model_sha256=info['checkpoint_sha256'],bank=str(bank))
    if marker.exists() and json.loads(marker.read_text(encoding='utf-8'))==binding and (destination/'planner.pt').is_file():return
    import torch
    ck=torch.load(model,map_location='cpu',weights_only=True);ck['bank']=str(bank)
    destination.mkdir(parents=True,exist_ok=True);temp=destination/'planner.pending.pt';torch.save(ck,temp);temp.replace(destination/'planner.pt')
    atomic(destination/'ready.json',dict(schema=ck['schema'],checkpoint=str(destination/'planner.pt'),bank=str(bank),
        trained=True,training_completed=True,quality_validated=True,parameters=info['parameters'],risk_policy=ck['risk_policy']))
    atomic(marker,binding)

def verify_api_identity(url):
    try:
        with urllib.request.urlopen(url+'/api/status',timeout=3) as response:data=json.load(response)
        if data.get('release_root')!=str(ROOT):raise RuntimeError('该端口已有其他 MCT 后台，请关闭旧后台或设置 MCT_PORT 后重试')
    except (OSError,ValueError) as exc:raise RuntimeError('无法核对本地服务身份，请检查端口') from exc
