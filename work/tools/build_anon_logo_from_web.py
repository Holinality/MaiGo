"""Build the local Anon logo from the official character artwork."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import urllib.request

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRect, QRectF, Qt
from PySide6.QtGui import (QColor, QGuiApplication, QImage, QLinearGradient, QPainter,
                           QPainterPath, QPen)

from build_logo_assets import write_ico


SOURCE_URL = "https://cdn.donmai.us/original/3b/f5/3bf59de50a2e8896fa4306da9aecb779.webp"
OFFICIAL_PAGE = "https://bang-dream-on.bushimo.jp/character/mygo/chihaya-anon/"
ARCHIVE_PAGE = "https://danbooru.donmai.us/posts/10595777"
SOURCE_SHA256 = "f33d8445778a5d01c29fcccfdd3f14a9a30826de2e914802d8352b38c9f37f24"
ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "work" / "assets"


def ensure_source(candidate: Path | None = None) -> Path:
    source = ASSETS / "anon-logo-source.webp"
    ASSETS.mkdir(parents=True, exist_ok=True)
    if candidate is not None:
        source.write_bytes(Path(candidate).read_bytes())
    if not source.is_file():
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "MaiGo-Logo-Builder/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            source.write_bytes(response.read())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Anon source artwork checksum mismatch")
    return source


def rounded(image: QImage) -> QImage:
    size = 1024
    result = QImage(size, size, QImage.Format_ARGB32)
    result.fill(Qt.transparent)
    painter = QPainter(result)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setRenderHint(QPainter.SmoothPixmapTransform)

    frame = QPainterPath()
    frame.addRoundedRect(QRectF(24, 24, 976, 976), 264, 264)
    painter.setClipPath(frame)
    gradient = QLinearGradient(40, 20, 980, 1000)
    gradient.setColorAt(0, QColor("#ffd8e8"))
    gradient.setColorAt(.52, QColor("#fff9fc"))
    gradient.setColorAt(1, QColor("#c9f5ef"))
    painter.fillPath(frame, gradient)
    painter.setClipping(False)

    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(255, 255, 255, 68))
    painter.drawEllipse(QRectF(-90, -120, 650, 650))
    painter.setBrush(QColor(112, 222, 216, 38))
    painter.drawEllipse(QRectF(600, 600, 560, 560))

    crop = image.copy(QRect(480, 0, 920, 920)).scaled(
        920, 920, Qt.KeepAspectRatio, Qt.SmoothTransformation
    )
    painter.drawImage(QRectF(52, 62, 920, 920), crop)

    for x, y, radius, color in (
        (156, 160, 14, QColor("#ff8fba")),
        (862, 172, 10, QColor("#75dcd5")),
        (836, 846, 13, QColor("#ff9ec2")),
        (188, 822, 9, QColor("#fff")),
    ):
        painter.setBrush(color)
        painter.drawEllipse(QRectF(x - radius, y - radius, radius * 2, radius * 2))

    painter.setClipping(True)
    painter.setClipPath(frame)
    painter.setPen(QPen(QColor(255, 255, 255, 205), 12))
    painter.setBrush(Qt.NoBrush)
    painter.drawRoundedRect(QRectF(31, 31, 962, 962), 258, 258)
    painter.end()
    return result


def png_bytes(image: QImage) -> bytes:
    payload = QByteArray()
    buffer = QBuffer(payload)
    if not buffer.open(QIODevice.WriteOnly) or not image.save(buffer, "PNG"):
        raise RuntimeError("Could not encode generated Anon logo")
    return bytes(payload)


def write_wrapper(path: Path) -> None:
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" role="img" '
        'aria-label="千早爱音 · Mai Go!!!!!">\n'
        '  <image href="mct-logo.png" width="64" height="64"/>\n'
        '</svg>\n',
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    source = ensure_source(args.source)
    _application = QGuiApplication.instance() or QGuiApplication([])
    artwork = QImage(str(source))
    if artwork.isNull():
        raise RuntimeError(f"Could not load Anon source artwork: {source}")
    logo = rounded(artwork.convertToFormat(QImage.Format_ARGB32))
    png_path = ASSETS / "mct-logo.png"
    png_path.write_bytes(png_bytes(logo.scaled(512, 512, Qt.KeepAspectRatio, Qt.SmoothTransformation)))
    write_wrapper(ASSETS / "mct-logo.svg")
    ico_images = []
    for size in (16, 24, 32, 48, 64, 128, 256):
        scaled = logo.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        ico_images.append((size, png_bytes(scaled)))
    write_ico(ASSETS / "mct-logo.ico", ico_images)
    metadata = {
        "schema": "maigo-anon-logo/1",
        "character": "千早爱音 / Chihaya Anon",
        "source": SOURCE_URL,
        "user_supplied": args.source is not None,
        "official_page": OFFICIAL_PAGE,
        "archive_page": ARCHIVE_PAGE,
        "source_sha256": SOURCE_SHA256,
        "note": "Official character artwork is credited to its respective rights holders; "
                "this local project logo does not claim original authorship.",
    }
    (ASSETS / "ANON_LOGO_SOURCE.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {png_path} and {ASSETS / 'mct-logo.ico'}")


if __name__ == "__main__":
    main()
