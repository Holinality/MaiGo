"""Embed the locally saved MiaView Web player in the desktop console."""
from __future__ import annotations

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView

from app_version import RELEASE_NAME


class MiaViewWebDialog(QDialog):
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
        self.view.loadStarted.connect(lambda: self.status.setText("正在加载本地 MiaView Web…"))
        self.view.loadFinished.connect(self._loaded)
        self.view.load(QUrl(url))

    def _loaded(self, ok: bool) -> None:
        self.status.setText("本地 MiaView Web 已就绪" if ok else "MiaView Web 加载失败")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.view.stop()
        self.view.setUrl(QUrl("about:blank"))
        super().closeEvent(event)
