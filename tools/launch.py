"""Apply the saved CUDA device to MaiGo!!!!! desktop and loopback web."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))


def apply_gpu_config(path=ROOT / "gpu_config.json"):
    if not path.is_file():
        return
    settings = json.loads(path.read_text(encoding="utf-8-sig"))
    uuid = settings.get("gpu_uuid")
    if isinstance(uuid, str) and uuid.startswith("GPU-"):
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        return
    # Older installers saved a numeric index without a UUID.
    index = settings.get("gpu_index")
    if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
        return
    raise ValueError("gpu_config.json 中的显卡设置无效，请重新配置环境。")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web", action="store_true", help="启动本地网页界面")
    parser.add_argument("--compare", action="store_true", help="打开桌面谱面对比页并载入已保存的生成参数")
    args = parser.parse_args(argv)
    apply_gpu_config()
    os.environ["MCT_PYTHON"] = str(Path(sys.executable).with_name("python.exe"))
    if not (ROOT / "work/checker/judge.py").is_file():
        raise RuntimeError("缺少独立检查器，请先运行「一键配置环境.cmd」。")
    if args.web:
        from training_dashboard import main as dashboard_main
        sys.argv[:] = [sys.argv[0], "--open"]
        dashboard_main()
        return 0
    from mct_desktop_qt import main as desktop_main
    return desktop_main()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"MaiGo!!!!! 启动失败。{exc}", file=sys.stderr)
        raise SystemExit(1) from None
