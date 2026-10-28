"""Structured checks distinguish host execution, policy tests and untested GPUs."""
from pathlib import Path
import argparse,importlib.metadata,json,os,shutil,subprocess,sys,tempfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'work'));sys.path.insert(0,str(ROOT/'tools'))

def run(require_cuda=False,download_models=False):
    import torch
    from release_runtime import initialize
    from hardware_policy import gpu_policy,supports_arch
    initialize();checks=[]
    if sys.version_info[:2]!=(3,11):raise RuntimeError('发布版锁定 Python 3.11，其他版本尚未验收')
    cuda=torch.cuda.is_available()
    if require_cuda and not cuda:raise RuntimeError('CUDA 不可用，不允许误报 NVIDIA 部署成功')
    device=torch.device('cuda' if cuda else 'cpu')
    if cuda:
        cap=torch.cuda.get_device_capability();arches=torch.cuda.get_arch_list()
        if not supports_arch(cap,arches):raise RuntimeError(f'Wheel 不包含兼容 {cap} 的内核：{arches}')
        policy=gpu_policy(*cap);modern=cap[0]>=7
        torch.backends.cuda.enable_flash_sdp(modern);torch.backends.cuda.enable_mem_efficient_sdp(modern)
        torch.backends.cuda.enable_cudnn_sdp(modern);torch.backends.cuda.enable_math_sdp(True)
    else:cap=None;policy=None
    from mct_v4_model import PhrasePlanner
    model=PhrasePlanner().to(device);model.train()
    prediction=model(torch.randn(2,246,device=device));risk=model.risk(torch.randn(2,28,device=device))
    loss=prediction.square().mean()+risk.square().mean();loss.backward()
    if cuda:torch.cuda.synchronize()
    if not torch.isfinite(loss):raise RuntimeError('基线前向/反向不稳定')
    checks.append('baseline-forward-backward')
    baseline=torch.load(ROOT/'models/baseline/planner.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(baseline['model'],strict=True);checks.append('baseline-checkpoint-load')
    from quality_gate import publish_candidate
    with tempfile.TemporaryDirectory() as tmp:
        state=publish_candidate('&first=0\n&inote_5=(120){4}1,3,5,7,E\n',Path(tmp)/'maidata.txt',5,ROOT/'work/muri-checker.json')
        if not state['passed']:raise RuntimeError('独立检查器不通过：'+str(state))
        if state.get('safety_policy',{}).get('collision_ms')!=400:raise RuntimeError('检查器碰撞策略不再是 400ms')
    checks.append('independent-checker-400ms')
    import PySide6,soundfile,librosa,numpy as np
    with tempfile.TemporaryDirectory() as tmp:
        from dataset_v2 import extract_audio
        audio=Path(tmp)/'probe.wav';t=np.arange(33075,dtype=np.float32)/22050
        soundfile.write(audio,np.sin(t*2*np.pi*440)*.1,22050)
        features=extract_audio(audio)
        if features.shape[1]!=80 or not np.isfinite(features).all():raise RuntimeError('音频解码/特征提取失败')
    checks.append('audio-decode-and-80d-features')
    from PySide6.QtWidgets import QApplication
    from PySide6.QtQml import QQmlEngine,QQmlComponent
    from PySide6.QtCore import QUrl,qVersion
    app=QApplication.instance() or QApplication([]);engine=QQmlEngine();component=QQmlComponent(engine)
    from release_runtime import configure_fonts
    configure_fonts()
    from PySide6.QtGui import QFont,QFontMetrics
    cjk=QFontMetrics(QFont('Microsoft YaHei')).inFontUcs4(ord('谱'))
    if require_cuda and os.name=='nt' and not cjk:raise RuntimeError('缺少中文字体，请先安装 Windows 中文字体组件')
    component.setData(b'import QtQml\nQtObject { property bool valid: true }',QUrl())
    obj=component.create()
    if obj is None:raise RuntimeError('Qt/QML 运行库加载失败：'+str(component.errors()))
    checks.append('qt-qml-native-runtime')
    if download_models:
        sys.path.insert(0,str(ROOT/'work/vendor-structure'))
        from allin1.models import load_pretrained_model
        from demucs.pretrained import get_model
        load_pretrained_model('harmonix-fold0',cache_dir=ROOT/'output-mct-v4/structure-cache/models',device='cpu')
        get_model('htdemucs');checks.append('structure-models-ready')
    from mct_v4_dashboard import artifacts
    bank,ready=artifacts()
    if not ready:checks.append('inference-library-not-imported')
    report=dict(passed=True,python=sys.version.split()[0],torch=torch.__version__,cuda_runtime=torch.version.cuda,
        actual_device=str(device),actual_gpu=torch.cuda.get_device_name() if cuda else None,capability=cap,policy=policy,
        library_ready=bool(ready),checks=checks,qt=qVersion(),pyside=PySide6.__version__,soundfile=soundfile.__version__,
        libsndfile=soundfile.__libsndfile_version__,librosa=librosa.__version__,numpy=np.__version__,cjk_font_available=cjk,full_song_quality_certified=False)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-cuda',action='store_true');p.add_argument('--download-models',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args();report=run(a.require_cuda,a.download_models)
    if a.output:a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
