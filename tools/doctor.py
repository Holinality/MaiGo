"""Check the local MaiGo!!!!! runtime with real, isolated operations."""
import argparse
import json
import os
from pathlib import Path
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work"))


def check_runtime_device(torch, require_cuda):
    from hardware_policy import gpu_policy, supports_arch

    cuda = torch.cuda.is_available()
    if require_cuda and not cuda:
        raise RuntimeError(f"CUDA 不可用。当前 PyTorch 为 {torch.__version__}。请检查显卡驱动后重新配置。")
    if not cuda:
        return torch.device("cpu"), None, [], None
    capability = torch.cuda.get_device_capability()
    architectures = torch.cuda.get_arch_list()
    if not supports_arch(capability, architectures):
        raise RuntimeError(f"PyTorch 安装包缺少 GPU {capability} 的兼容内核。安装包内核为 {architectures}。")
    policy = gpu_policy(*capability)
    modern = policy["amp_allowed"]
    torch.backends.cuda.enable_flash_sdp(modern)
    torch.backends.cuda.enable_mem_efficient_sdp(modern)
    torch.backends.cuda.enable_cudnn_sdp(modern)
    torch.backends.cuda.enable_math_sdp(True)
    return torch.device("cuda"), capability, architectures, policy


def check_model(torch, device):
    from mct_v4_model import PhrasePlanner

    model = PhrasePlanner().to(device).train()
    prediction = model(torch.randn(2, 246, device=device))
    risk = model.risk(torch.randn(2, 28, device=device))
    query = torch.randn(1, 2, 16, 32, device=device, requires_grad=True)
    attended = torch.nn.functional.scaled_dot_product_attention(query, query, query)
    loss = prediction.square().mean() + risk.square().mean() + attended.square().mean()
    loss.backward()
    torch.optim.AdamW(model.parameters(), fused=False, foreach=False).step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    if not torch.isfinite(loss) or not torch.isfinite(query.grad).all():
        raise RuntimeError("基线或注意力前向、反向运算出现非有限值。")
    baseline = torch.load(ROOT / "models/baseline/planner.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(baseline["model"], strict=True)


def check_audio(soundfile, numpy):
    from dataset_v2 import extract_audio
    from track_audio import write_track_mp3

    with tempfile.TemporaryDirectory() as directory:
        folder = Path(directory)
        audio = folder / "probe.wav"
        timeline = numpy.arange(33075, dtype=numpy.float32) / 22050
        tone = numpy.sin(2 * numpy.pi * (280 + 42 * timeline) * timeline) * .08
        soundfile.write(audio, tone, 22050)
        features = extract_audio(audio)
        if features.ndim != 2 or features.shape[1] != 80 or not numpy.isfinite(features).all():
            raise RuntimeError("音频解码或频谱特征检测失败。")
        encoded = folder / "track.mp3"
        write_track_mp3(audio, encoded)
        if soundfile.info(encoded).subtype != "MPEG_LAYER_III":
            raise RuntimeError("MP3 导出检测失败。")


def check_rules():
    from quality_gate import publish_candidate

    with tempfile.TemporaryDirectory() as directory:
        state = publish_candidate(
            "&first=0\n&inote_5=(120){4}1,3,5,7,E\n",
            Path(directory) / "maidata.txt", 5, ROOT / "work/muri-checker.json",
        )
    if not state["passed"]:
        raise RuntimeError(f"独立检查器未通过。{state}")
    if state.get("safety_policy", {}).get("collision_ms") != 400:
        raise RuntimeError("独立检查器的碰撞策略应为 400 ms。")


def check_qml():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QObject, Property, QUrl, Signal, Slot, qVersion
    from PySide6.QtGui import QFont, QFontMetrics
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuickControls2 import QQuickStyle
    from PySide6.QtWidgets import QApplication
    from release_runtime import configure_fonts

    class ProbeBackend(QObject):
        statusChanged = Signal()
        systemChanged = Signal()
        connectedChanged = Signal()
        actionPendingChanged = Signal()
        configSaved = Signal()
        toast = Signal(str, bool)
        status = Property("QVariantMap", lambda _: {}, notify=statusChanged)
        system = Property("QVariantMap", lambda _: {}, notify=systemChanged)
        connected = Property(bool, lambda _: False, notify=connectedChanged)
        actionPending = Property(bool, lambda _: False, notify=actionPendingChanged)
        musicLabelsActive = Property(bool, lambda _: False, constant=True)
        musicLabelsReady = Property(bool, lambda _: False, constant=True)
        musicLabelsMessage = Property(str, lambda _: "", constant=True)

        @Slot()
        def start(self):
            pass

    QQuickStyle.setStyle("Basic")
    app = QApplication.instance() or QApplication([])
    configure_fonts()
    metrics = QFontMetrics(QFont("Microsoft YaHei"))
    font_available = metrics.inFontUcs4(ord("谱"))
    backend = ProbeBackend()
    engine = QQmlApplicationEngine()
    diagnostics = []
    engine.warnings.connect(lambda warnings: diagnostics.extend(item.toString() for item in warnings))
    engine.rootContext().setContextProperty("backend", backend)
    engine.load(QUrl.fromLocalFile(str(ROOT / "work/qml/MctDashboard.qml")))
    app.processEvents()
    if not engine.rootObjects() or diagnostics:
        raise RuntimeError(f"桌面 QML 加载失败。{diagnostics}")
    engine.rootObjects()[0].close()
    return qVersion(), font_available


def prepare_structure_models():
    from structure_runtime import prepare_structure_runtime
    prepare_structure_runtime(ROOT / "work/vendor-structure")
    from allin1.models import load_pretrained_model
    from demucs.pretrained import get_model

    load_pretrained_model("harmonix-fold0", cache_dir=ROOT / "output-mct-v4/structure-cache/models", device="cpu")
    get_model("htdemucs")


def prepare_mert(numpy):
    from mert_audio import FEATURE_LAYER, GLOBAL_FRAMES, HIDDEN_SIZE, MERTExtractor, SAMPLE_RATE

    timeline = numpy.arange(SAMPLE_RATE, dtype=numpy.float32) / SAMPLE_RATE
    tone = numpy.sin(2 * numpy.pi * 440 * timeline) * .08
    local, global_features = MERTExtractor("cpu").extract_signal(tone, SAMPLE_RATE)
    if (local.ndim != 2 or not len(local) or local.shape[1] != HIDDEN_SIZE
            or global_features.shape != (GLOBAL_FRAMES, HIDDEN_SIZE)
            or not numpy.isfinite(local).all() or not numpy.isfinite(global_features).all()):
        raise RuntimeError(f"MERT 第 {FEATURE_LAYER} 层的音频特征检测失败。")


def run(require_cuda=False, download_models=False, *, require_library=False, prepare_mert_model=False):
    if sys.version_info[:2] != (3, 11) or struct.calcsize("P") != 8:
        raise RuntimeError("请使用 64 位 Python 3.11。")
    import librosa
    import numpy
    import PySide6
    import soundfile
    import torch
    import torchaudio
    from release_runtime import initialize

    initialize()
    device, capability, architectures, policy = check_runtime_device(torch, require_cuda)
    check_model(torch, device)
    check_rules()
    check_audio(soundfile, numpy)
    qt_version, font_available = check_qml()
    checks = [
        "baseline-load-and-optimizer-step", "attention-forward-backward",
        "independent-checker-400ms", "audio-decode-80d-and-mp3-export", "desktop-qml",
    ]
    if download_models:
        prepare_structure_models()
        checks.append("structure-models-ready")
    if prepare_mert_model:
        prepare_mert(numpy)
        checks.append("mert-weights-and-1024d-extraction")

    from mct_v4_dashboard import artifacts
    _, ready = artifacts()
    if require_library and not ready:
        raise RuntimeError("配置库未就绪，无法通过完整部署检查。")
    return dict(
        passed=True, python=sys.version.split()[0], torch=torch.__version__, torchaudio=torchaudio.__version__,
        cuda_runtime=torch.version.cuda, actual_device=str(device),
        actual_gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
        capability=capability, architectures=architectures, policy=policy, library_ready=bool(ready),
        checks=checks, qt=qt_version, pyside=PySide6.__version__, soundfile=soundfile.__version__,
        libsndfile=soundfile.__libsndfile_version__, librosa=librosa.__version__, numpy=numpy.__version__,
        cjk_font_available=font_available, full_song_quality_certified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--require-library", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--prepare-mert", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = run(args.require_cuda, args.download_models, require_library=args.require_library,
                     prepare_mert_model=args.prepare_mert)
    except Exception as exc:
        report = dict(passed=False, error=str(exc))
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
