"""Embed the locally saved MiaView Web player in the desktop console."""
from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from app_version import RELEASE_NAME


_PLAYER_STATE = """(() => {
    const status = document.getElementById('status');
    if (status) return status.dataset.playerState || 'loading';
    // The lightweight HTML player is served when MiaView assets are absent.
    const audio = document.getElementById('track');
    if (document.getElementById('error')?.textContent || audio?.error) return 'error';
    return audio?.readyState >= 1 ? 'ready' : 'loading';
})()"""


class MiaViewWebDialog(QDialog):
    fallbackRequested = Signal(str)

    def __init__(self, url: str, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle(f"{RELEASE_NAME} · MiaView Web")
        self.resize(1120, 780)
        self.setMinimumSize(760, 540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.view = QWebEngineView(self)
        settings = self.view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.WebGLEnabled, True)
        layout.addWidget(self.view, 1)
        self.status = QLabel("正在加载本地 MiaView Web…", self)
        self.status.setStyleSheet(
            "padding:6px 10px;color:#6f6178;background:#fff7fb;"
            "border-top:1px solid #f1c6d8;"
        )
        layout.addWidget(self.status)
        self._closed = False
        self._failed = False
        self._checking = False
        self._poll = QTimer(self, interval=250)
        self._poll.timeout.connect(self._check_player)
        self._deadline = QTimer(self, singleShot=True, interval=120000)
        self._deadline.timeout.connect(lambda: self._fail("MiaView 播放器加载超时"))
        self.finished.connect(self._stop_checks)
        self.view.renderProcessTerminated.connect(lambda *_: self._fail("MiaView 渲染进程已退出"))
        self.view.loadFinished.connect(self._loaded)
        self._deadline.start()
        self.view.load(QUrl(url))

    def _loaded(self, ok: bool) -> None:
        if self._closed or self._failed:
            return
        if not ok:
            self._fail("MiaView 网页加载失败")
            return
        # HTML completion precedes SDK initialization, WebGL and chart loading.
        self._poll.start()
        self._check_player()

    def _check_player(self) -> None:
        if self._closed or self._failed or self._checking:
            return
        self._checking = True
        self.view.page().runJavaScript(_PLAYER_STATE, self._player_state)

    def _player_state(self, state) -> None:
        self._checking = False
        if self._closed or self._failed:
            return
        if state == "error":
            self._fail("MiaView 播放器无法运行")
        elif state == "ready" and self._deadline.isActive():
            self._deadline.stop()
            self._poll.setInterval(1500)
            self.status.setText("本地 MiaView Web 已就绪")

    def _fail(self, reason: str) -> None:
        if self._closed or self._failed:
            return
        self._failed = True
        self._poll.stop()
        self._deadline.stop()
        self.status.setText(reason)
        self.fallbackRequested.emit(reason)

    def _stop_checks(self) -> None:
        self._closed = True
        self._poll.stop()
        self._deadline.stop()

    def closeEvent(self, event: QCloseEvent) -> None:
        self._stop_checks()
        self.view.stop()
        self.view.setUrl(QUrl("about:blank"))
        super().closeEvent(event)
