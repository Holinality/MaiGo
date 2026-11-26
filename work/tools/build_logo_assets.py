"""Render the vector app logo into a multi-resolution Windows ICO."""
from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QByteArray, QBuffer, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


def render_png(renderer: QSvgRenderer, size: int) -> bytes:
    image = QImage(size, size, QImage.Format_ARGB32)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()

    payload = QByteArray()
    buffer = QBuffer(payload)
    if not buffer.open(QIODevice.WriteOnly) or not image.save(buffer, "PNG"):
        raise RuntimeError(f"Could not render {size}x{size} PNG")
    return bytes(payload)


def write_ico(path: Path, images: list[tuple[int, bytes]]) -> None:
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = 6 + 16 * len(images)
    entries = []
    payloads = []
    for size, payload in images:
        dimension = 0 if size >= 256 else size
        entries.append(struct.pack("<BBBBHHII", dimension, dimension, 0, 0, 1, 32,
                                   len(payload), offset))
        payloads.append(payload)
        offset += len(payload)
    path.write_bytes(header + b"".join(entries) + b"".join(payloads))


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=root / "work/assets/mct-logo.svg")
    parser.add_argument("--output", type=Path, default=root / "work/assets/mct-logo.ico")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()

    _application = QGuiApplication.instance() or QGuiApplication([])
    renderer = QSvgRenderer(str(args.source))
    if not renderer.isValid():
        raise RuntimeError(f"Invalid SVG logo: {args.source}")
    sizes = (16, 24, 32, 48, 64, 128, 256)
    images = [(size, render_png(renderer, size)) for size in sizes]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_ico(args.output, images)
    if args.preview:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        args.preview.write_bytes(render_png(renderer, 512))
    print(f"Wrote {args.output} ({len(images)} sizes)")


if __name__ == "__main__":
    main()
