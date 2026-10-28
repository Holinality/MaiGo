"""Keep startup errors visible, then run the real Qt/QML desktop."""
from pathlib import Path
import json,os,subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'work'))

def main():
    from release_runtime import initialize
    initialize()
    settings=ROOT/'gpu_config.json'
    if settings.exists():os.environ['CUDA_VISIBLE_DEVICES']=str(json.loads(settings.read_text(encoding='utf-8-sig'))['gpu_index'])
    if not (ROOT/'work/checker/judge.py').is_file():raise RuntimeError('请先运行一键配置环境，缺少独立检查器')
    from mct_desktop_qt import main as gui_main
    return gui_main()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception as exc:print('启动失败：'+str(exc),file=sys.stderr);raise SystemExit(1)
