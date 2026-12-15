"""Native desktop console with an on-demand chart preview."""
from __future__ import annotations

import json
import hashlib
import os
import subprocess
import sys
import ctypes
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Property, QLockFile, QProcess, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices, QIcon, QWindow
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtQml import QQmlApplicationEngine
from PySide6.QtQuickControls2 import QQuickStyle
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox
from app_version import APP_NAME, RELEASE_NAME, VERSION
from dashboard_endpoint import (DashboardIdentityError, local_url, open_local, preferred_port, probe,
                                select_endpoint, validate_identity)


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
QML = WORK / "qml" / "MctDashboard.qml"
ICON = WORK / "assets" / "maigo-wordmark.ico"
API_ROOT = local_url(preferred_port())
INSTANCE_NAME = "maigo-" + hashlib.sha256(os.path.normcase(str(ROOT)).encode()).hexdigest()[:16]


def music_label_args(values: dict[str, Any]) -> tuple[list[str], Path]:
    """Build an analysis job. The optional dual model only reads its two bar heads."""
    def field(name):
        value = values.get(name)
        return "" if value is None else str(value).strip()

    def input_file(name, title):
        path = Path(field(name)).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"请选择有效的{title}文件")
        return str(path)

    mode = field("mode")
    if mode not in ("audio", "fit"):
        raise ValueError("请选择 Audio 或 Fit 打标模式")
    args = ["-X", "utf8", "-u", str(WORK / "label_music.py"),
            "--audio", input_file("audio", "音频"), "--difficulty", field("difficulty"),
            "--level", field("level"), "--device", "auto"]
    if mode == "fit":
        # Fit always reads the source clock, including its offset and tempo map.
        args.extend(["--source", input_file("source", "原谱")])
    else:
        for name in ("bpm", "offset"):
            if field(name):
                args.extend(["--" + name, field(name)])
    if values.get("use_dual"):
        args.extend(["--transformer-checkpoint", input_file("checkpoint", "双流检查点"),
                     "--chart-type", field("chart_type") or "dx"])
        if field("mert_model"):
            args.extend(["--mert-model", field("mert_model")])
    if field("sections"):
        args.extend(["--sections", input_file("sections", "段落标注")])
    parent = (Path(field("output")).expanduser().resolve() if field("output")
              else ROOT / "output-mct-v4" / "music-labels")
    parent.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=time.strftime(f"labels-{mode}-%Y%m%d-%H%M%S-"), dir=parent))
    return args + ["--output", str(folder)], folder


def ensure_api() -> str:
    """Connect to this release; leave older and unrelated listeners alone."""
    from release_runtime import initialize
    initialize()
    pinned = (ROOT / 'output-mct-v4' / 'preview-pair.json').is_file()
    port, existing = select_endpoint(ROOT, require_comparison=pinned)
    url = local_url(port)
    if existing:
        return url
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    executable = Path(sys.executable).with_name("python.exe")
    log = Path(tempfile.gettempdir()) / f"{INSTANCE_NAME}-{port}-startup.log"
    with log.open("wb") as errors:
        process = subprocess.Popen(
            [str(executable), "-X", "utf8", str(WORK / "training_dashboard.py"), "--port", str(port)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
            creationflags=flags, env={**os.environ, "PYTHONUTF8": "1"},
        )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        state = probe(port)
        if state:
            validate_identity(state, ROOT)
            return url
        if process.poll() is not None:
            break
        time.sleep(.12)
    raise DashboardIdentityError(f'本地服务未能在端口 {port} 启动。启动日志位于\n{log}')


class DashboardBackend(QObject):
    statusChanged = Signal()
    systemChanged = Signal()
    connectedChanged = Signal()
    actionPendingChanged = Signal()
    musicLabelsChanged = Signal()
    toast = Signal(str, bool)
    configSaved = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._status: dict[str, Any] = {}
        self._system: dict[str, Any] = {}
        self._connected = False
        self._token = ""
        self._pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="mct-ui")
        self._status_pending = False
        self._system_pending = False
        self._action_pending = False
        self._identity_error = ""
        self._label_process: QProcess | None = None
        self._label_cancelled = False
        self._label_report: Path | None = None
        self._music_studio = None
        self._studio_pending = None
        self._closing = False
        self._label_message = ""

        self.status_timer = QTimer(self)
        self.status_timer.setInterval(2000)
        self.status_timer.timeout.connect(self.refreshStatus)
        self.system_timer = QTimer(self)
        self.system_timer.setInterval(1000)
        self.system_timer.timeout.connect(self.refreshSystem)

    @Property("QVariantMap", notify=statusChanged)
    def status(self) -> dict[str, Any]:
        return self._status

    @Property("QVariantMap", notify=systemChanged)
    def system(self) -> dict[str, Any]:
        return self._system

    @Property(bool, notify=connectedChanged)
    def connected(self) -> bool:
        return self._connected

    @Property(bool, notify=actionPendingChanged)
    def actionPending(self) -> bool:
        return self._action_pending

    def _begin_action(self) -> bool:
        if not self._connected:
            self.toast.emit(self._identity_error or "本地服务未连接", True)
            return False
        if self._action_pending:
            self.toast.emit("上一个操作尚未完成，请稍候", True)
            return False
        self._action_pending = True
        self.actionPendingChanged.emit()
        return True

    def _end_action(self) -> None:
        self._action_pending = False
        self.actionPendingChanged.emit()

    def _set_connected(self, value: bool) -> None:
        if self._connected != value:
            self._connected = value
            self.connectedChanged.emit()

    @staticmethod
    def _read_json(request: urllib.request.Request | str, timeout: float = 5.0) -> dict[str, Any]:
        with open_local(request, timeout) as response:
            return json.load(response)

    def _get(self, path: str) -> dict[str, Any]:
        request = urllib.request.Request(API_ROOT + path, headers={"Cache-Control": "no-store"})
        return self._read_json(request)

    def _post(self, path: str, data: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = json.dumps(data or {}, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            API_ROOT + path,
            data=payload,
            headers={"Content-Type": "application/json", "X-Dashboard-Token": self._token},
            method="POST",
        )
        try:
            result = self._read_json(request, timeout=20.0)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.load(exc)
                raise RuntimeError(detail.get("error") or f"HTTP {exc.code}") from exc
            except (ValueError, AttributeError):
                raise RuntimeError(f"HTTP {exc.code}") from exc
        if result.get("ok") is False:
            raise RuntimeError(result.get("error") or "操作失败")
        return result

    @Slot()
    def start(self) -> None:
        self.status_timer.start()
        self.system_timer.start()
        self.refreshStatus()
        self.refreshSystem()

    @Slot()
    def refreshStatus(self) -> None:
        if self._status_pending:
            return
        self._status_pending = True
        future = self._pool.submit(self._get, "/api/status")

        def done() -> None:
            try:
                value = future.result()
                validate_identity(value, ROOT)
                self._identity_error = ""
                self._status = value
                self._token = value.get("control_token", self._token)
                self.statusChanged.emit()
                self._set_connected(True)
            except DashboardIdentityError as exc:
                self._set_connected(False)
                self._token = ""
                self._status = {}
                self.statusChanged.emit()
                error = str(exc)
                if error != self._identity_error:
                    self._identity_error = error
                    self.toast.emit(error, True)
            except Exception:
                self._set_connected(False)
            finally:
                self._status_pending = False

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    @Slot()
    def refreshSystem(self) -> None:
        if self._system_pending:
            return
        self._system_pending = True
        future = self._pool.submit(self._get, "/api/system")

        def done() -> None:
            try:
                self._system = future.result()
                self.systemChanged.emit()
            except Exception:
                # System telemetry is optional. Only /api/status establishes
                # control readiness and supplies the current mutation token.
                pass
            finally:
                self._system_pending = False

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    def _submit_post(self, path: str, data: dict[str, Any] | None = None) -> None:
        if not self._begin_action():
            return
        future = self._pool.submit(self._post, path, data)

        def done() -> None:
            try:
                value = future.result()
                self.toast.emit(value.get("message", "操作已提交"), False)
                self.refreshStatus()
            except Exception as exc:
                self.toast.emit(str(exc), True)
            finally:
                self._end_action()

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    @Slot(str)
    def v3Action(self, action: str) -> None:
        self._submit_post(f"/api/v3/{action}")

    @Slot(str, "QVariantMap")
    def v4Action(self, action: str, values: dict[str, Any]) -> None:
        self._submit_post(f"/api/v5/{action}", dict(values))

    @Slot("QVariantMap")
    def saveV3(self, values: dict[str, Any]) -> None:
        if not self._begin_action():
            return
        future = self._pool.submit(self._post, "/api/v3/config", dict(values))

        def done() -> None:
            try:
                future.result()
                self.configSaved.emit()
                self.toast.emit("V3 参数已保存", False)
                self.refreshStatus()
            except Exception as exc:
                self.toast.emit(str(exc), True)
            finally:
                self._end_action()

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    @Slot("QVariantMap", str)
    def saveAndV3Action(self, values: dict[str, Any], action: str) -> None:
        """Persist the values visible in the form before starting a V3 job."""
        if not self._begin_action():
            return
        def work() -> dict[str, Any]:
            self._post("/api/v3/config", dict(values))
            return self._post(f"/api/v3/{action}")

        future = self._pool.submit(work)

        def done() -> None:
            try:
                value = future.result()
                self.configSaved.emit()
                self.toast.emit(value.get("message", "参数已保存，任务已启动"), False)
                self.refreshStatus()
            except Exception as exc:
                self.toast.emit(str(exc), True)
            finally:
                self._end_action()

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    @Slot("QVariantMap")
    def startGenerate(self, values: dict[str, Any]) -> None:
        self._submit_post("/api/generate/start", dict(values))

    @Slot()
    def stopGenerate(self) -> None:
        self._submit_post("/api/generate/stop")

    @Slot("QVariantMap")
    def openMusicStudio(self, values: dict[str, Any]) -> None:
        """Reuse an exact local match, otherwise run only the label worker."""
        if self._music_studio is not None:
            self._music_studio.raise_()
            self._music_studio.activateWindow()
            return
        if self.musicLabelsActive or self._closing or not self._begin_action():
            return
        from music_review import find_report
        params = dict(values)
        self._label_message = "正在核对音频和采音来源…"
        self.musicLabelsChanged.emit()
        future = self._pool.submit(find_report, params, ROOT, self._label_report)

        def done():
            self._end_action()
            if self._closing:
                return
            try:
                match = future.result()
                if match is not None:
                    self._show_music_studio(params, *match)
                    return
                self.startMusicLabels(params)
                if self.musicLabelsActive:
                    self._studio_pending = params
            except Exception as exc:
                self._studio_failure(exc)

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    def _studio_failure(self, exc):
        self._label_message = f"听谱助手无法打开。{exc}"
        self.musicLabelsChanged.emit()
        self.toast.emit(self._label_message, True)

    def _show_music_studio(self, values, path, report):
        from music_studio import MusicStudio
        from PySide6.QtCore import Qt
        dialog = MusicStudio(values['audio'],report)
        self._music_studio = dialog
        self._label_report = path.with_suffix('.html') if path.with_suffix('.html').is_file() else None
        self._label_message = "听谱助手已载入本地分析。保存的指示将在这首歌下次编谱时生效。"
        self.musicLabelsChanged.emit()

        def release(_result):
            if self._music_studio is dialog:
                self._music_studio = None
            dialog.deleteLater()

        dialog.finished.connect(release)
        dialog.setWindowModality(Qt.WindowModality.ApplicationModal)
        dialog.show()

    @Property(bool, notify=musicLabelsChanged)
    def musicLabelsActive(self) -> bool:
        return self._label_process is not None

    @Property(bool, notify=musicLabelsChanged)
    def musicLabelsReady(self) -> bool:
        return self._label_report is not None

    @Property(str, notify=musicLabelsChanged)
    def musicLabelsMessage(self) -> str:
        return self._label_message

    @Slot("QVariantMap")
    def startMusicLabels(self, values: dict[str, Any]) -> None:
        if self.musicLabelsActive or not self._begin_action():
            return
        self._label_report = None
        self._label_cancelled = False
        try:
            from runtime_python import python_executable
            program = str(python_executable())
            args, folder = music_label_args(values)
            process = QProcess(self)
            process.setWorkingDirectory(str(ROOT))
            process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
            process.setStandardOutputFile(str(folder / "labels.log"))
            process.setStandardInputFile(QProcess.nullDevice())
            process.finished.connect(lambda code, status: self._finish_labels(
                process, folder, code == 0 and status == QProcess.ExitStatus.NormalExit))
            process.errorOccurred.connect(lambda error: self._finish_labels(
                process, folder, False, process.errorString()) if error == QProcess.ProcessError.FailedToStart else None)
            self._label_process = process
            self._label_message = "正在分析音乐与原谱采音，沿用原谱偏移和变速。" if values["mode"] == "fit" else "正在分析音乐与节拍。"
            self.musicLabelsChanged.emit()
            if values.get("use_dual"):
                self._label_message = "正在对齐原生音频与 MERT，读取双流配置和节奏预测。"
                self.musicLabelsChanged.emit()
            process.start(program, args)
        except Exception as exc:
            if self._label_process is not None:
                self._label_process.deleteLater()
                self._label_process = None
            self._label_message = str(exc)
            self.musicLabelsChanged.emit()
            self._end_action()
            self.toast.emit(str(exc), True)

    def _finish_labels(self, process, folder, success, error="") -> None:
        if self._label_process is not process:
            return
        self._label_process = None
        process.deleteLater()
        report = folder / "music-labels.html"
        if self._label_cancelled:
            self._label_message = "音乐打标已取消。"
        elif success and report.is_file():
            self._label_report = report
            self._label_message = f"音乐打标已完成，报告保存在 {folder}"
        else:
            log = folder / "labels.log"
            self._label_message = f"音乐打标失败，{error or '详见 ' + str(log)}"
        self.musicLabelsChanged.emit()
        self._end_action()
        self.toast.emit(self._label_message, not self._label_cancelled and self._label_report is None)
        pending,self._studio_pending = self._studio_pending,None
        if pending and self._label_report and not self._closing:
            try:
                from music_review import analysis_key, _matches
                path = report.with_suffix('.json')
                data = json.loads(path.read_bytes())
                if not _matches(data,analysis_key(pending)):
                    raise ValueError('素材与分析结果不一致，请重新选择。')
                self._show_music_studio(pending,path,data)
            except Exception as exc:
                self._studio_failure(exc)

    @Slot()
    def stopMusicLabels(self) -> None:
        if self._label_process is not None and not self._label_cancelled:
            self._label_cancelled = True
            self._label_process.kill()

    @Slot()
    def openMusicLabels(self) -> None:
        report = self._label_report
        if not report or not report.is_file() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(report))):
            self.toast.emit("无法打开音乐标签报告，请检查输出目录。", True)

    def _show_preview(self, dialog) -> None:
        def forget(_):
            if getattr(self, "_chart_preview", None) is dialog:
                self._chart_preview = None
        dialog.finished.connect(forget)
        self._chart_preview = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _native_preview(self, url, document, background, *, failed=None, reason="") -> None:
        # A late WebEngine event must never replace a newer preview or reopen
        # the dialog the user just dismissed.
        if failed is not None and getattr(self, "_chart_preview", None) is not failed:
            return
        try:
            from native_chart_preview import ChartPreviewDialog
            dialog = ChartPreviewDialog(document, url + 'audio', background)
        except ImportError:
            if failed is None:
                QDesktopServices.openUrl(QUrl(url))
            else:
                self.toast.emit("MiaView Web 和本机预览均不可用", True)
            return
        except Exception as exc:
            self.toast.emit(f"本机预览启动失败：{exc}", True)
            return
        if failed is not None:
            failed.close()
            self.toast.emit(f"{reason}，已切换到本机预览", False)
        self._show_preview(dialog)

    @Slot()
    def openChartPreview(self) -> None:
        self._open_verified_preview("")

    @Slot(str)
    def openSavedPreview(self, mode: str) -> None:
        if mode in ("Fit", "Audio"):
            self._open_verified_preview(mode)

    def _open_verified_preview(self, mode: str) -> None:
        if not self._begin_action():
            return
        def load_preview():
            path = (self._post("/api/generate/compare-preview", {"mode": mode}) if mode
                    else self._post("/api/generate/preview", {}))["url"]
            if not path.startswith('/preview/'):
                raise ValueError('预览地址无效')
            document = self._get(path + 'data')
            image = None
            if document.get('background'):
                try:
                    with open_local(API_ROOT + path + 'background', timeout=8) as response:
                        image = response.read(16 * 1024 * 1024 + 1)
                        if len(image) > 16 * 1024 * 1024:
                            image = None
                except OSError:
                    pass
            return path, document, image

        future = self._pool.submit(load_preview)

        def done() -> None:
            try:
                path, document, background = future.result()
                old = getattr(self, '_chart_preview', None)
                if old is not None:
                    old.close()
                url = API_ROOT + path
                try:
                    from miaview_web_preview import MiaViewWebDialog
                    dialog = MiaViewWebDialog(url)
                except (ImportError, RuntimeError):
                    self._native_preview(url, document, background)
                    return
                dialog.fallbackRequested.connect(
                    lambda reason: self._native_preview(url, document, background, failed=dialog, reason=reason))
                self._show_preview(dialog)
            except Exception as exc:
                self.toast.emit(str(exc), True)
            finally:
                self._end_action()

        future.add_done_callback(lambda _f: QTimer.singleShot(0, self, done))

    @Slot()
    def openMiaCode(self) -> None:
        self._submit_post("/api/generate/miacode", {})

    @Slot()
    def configureMiaCode(self) -> None:
        path = self.pickPath("miacode")
        if path:
            self._submit_post("/api/tools/miacode", {"path": path})

    @Slot(str, result=str)
    def pickPath(self, kind: str) -> str:
        if kind == "output" or kind == "source_dir":
            return QFileDialog.getExistingDirectory(None, "选择目录", str(ROOT)) or ""
        if kind == "audio":
            path, _ = QFileDialog.getOpenFileName(None, "选择音频", str(ROOT), "音频 (*.mp3 *.wav *.flac *.ogg);;全部文件 (*)")
            return path
        if kind == "miacode":
            path, _ = QFileDialog.getOpenFileName(None, "选择 MiaCode.exe", str(Path.home() / 'Desktop'),
                                                   "MiaCode (MiaCode.exe);;可执行文件 (*.exe)")
            return path
        if kind == "sections":
            path, _ = QFileDialog.getOpenFileName(None, "选择段落标注", str(ROOT), "段落标注 (*.json *.csv *.lab);;全部文件 (*)")
            return path
        path, _ = QFileDialog.getOpenFileName(None, "选择谱面", str(ROOT), "maidata (maidata.txt *.txt);;全部文件 (*)")
        return path

    @Slot()
    def shutdown(self) -> None:
        self._closing = True
        if self._music_studio is not None:
            self._music_studio.close()
        self.status_timer.stop()
        self.system_timer.stop()
        process = self._label_process
        if process is not None:
            self.stopMusicLabels()
            process.waitForFinished(3000)
        dialog = getattr(self, '_chart_preview', None)
        if dialog is not None:
            dialog.close()
        self._pool.shutdown(wait=False, cancel_futures=True)


def main() -> int:
    global API_ROOT
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(f"MCT.Console.Baseline.{VERSION}")
        except (AttributeError, OSError):
            pass
    QQuickStyle.setStyle("Basic")
    app = QApplication(sys.argv)
    from release_runtime import configure_fonts
    configure_fonts()
    app.setApplicationName(APP_NAME)
    app.setApplicationDisplayName(RELEASE_NAME)
    app.setOrganizationName(APP_NAME)
    icon_path = ICON if ICON.is_file() else WORK / "assets" / "maigo-wordmark.png"
    app.setWindowIcon(QIcon(str(icon_path)))

    lock_path = Path(tempfile.gettempdir()) / f"{INSTANCE_NAME}-desktop.lock"
    lock = QLockFile(str(lock_path))
    lock.setStaleLockTime(30_000)
    if not lock.tryLock(100):
        if sys.platform == "win32":
            pid, *_ = lock.getLockInfo()
            if isinstance(pid, int) and pid > 0:
                ctypes.windll.user32.AllowSetForegroundWindow(pid)
        client = QLocalSocket()
        client.connectToServer(INSTANCE_NAME)
        if client.waitForConnected(1500):
            client.disconnectFromServer()
            return 0
        QMessageBox.information(None, RELEASE_NAME, "已有窗口正在启动，请稍候再双击快捷方式。")
        return 1
    instance = QLocalServer()
    instance.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    QLocalServer.removeServer(INSTANCE_NAME)
    if not instance.listen(INSTANCE_NAME):
        QMessageBox.critical(None, RELEASE_NAME, instance.errorString())
        return 2
    try:
        API_ROOT = ensure_api()
    except (RuntimeError, OSError, ValueError) as exc:
        QMessageBox.critical(None, RELEASE_NAME, str(exc))
        return 2

    backend = DashboardBackend()
    app.aboutToQuit.connect(backend.shutdown)
    engine = QQmlApplicationEngine()
    messages = []
    def load_warnings(warnings):
        messages.extend(item.toString() for item in warnings)
        if sys.stderr:
            print("\n".join(item.toString() for item in warnings), file=sys.stderr)
    engine.warnings.connect(load_warnings)
    engine.rootContext().setContextProperty("backend", backend)
    engine.load(QUrl.fromLocalFile(str(QML)))
    if not engine.rootObjects():
        QMessageBox.critical(None, RELEASE_NAME, "\n".join(messages) or f"无法加载界面文件 {QML}")
        return 2
    engine.warnings.disconnect(load_warnings)
    window = engine.rootObjects()[0]
    def activate_window():
        while instance.hasPendingConnections():
            client = instance.nextPendingConnection()
            client.disconnectFromServer()
            client.deleteLater()
        if window.visibility() == QWindow.Visibility.Minimized:
            window.showNormal()
        window.raise_()
        window.requestActivate()
    instance.newConnection.connect(activate_window)
    if instance.hasPendingConnections():
        activate_window()
    if os.environ.get("MCT_QA_PAGE"):
        engine.rootObjects()[0].setProperty("page", int(os.environ["MCT_QA_PAGE"]))
    screenshot_path = os.environ.get("MCT_QA_SCREENSHOT")
    if screenshot_path:
        def capture() -> None:
            window = engine.rootObjects()[0]
            image = app.primaryScreen().grabWindow(window.winId())
            if not image.save(screenshot_path):
                print(f"Unable to save QA screenshot: {screenshot_path}", file=sys.stderr)
            app.quit()
        QTimer.singleShot(int(os.environ.get("MCT_QA_QUIT_MS", "3500")), capture)
    elif os.environ.get("MCT_QA_QUIT_MS"):
        QTimer.singleShot(int(os.environ["MCT_QA_QUIT_MS"]), app.quit)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
