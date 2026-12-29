"""Fetch a verified MiaView Web player bundle for fully local hosting."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time
import urllib.request


BASE = "https://team-miacode.github.io/MiaView_Web/"
ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "work" / "vendor" / "MiaView_Web" / "player"
USER_AGENT = "MaiGo-MiaView-Bundler/1.0"
SDK_FILES = (
    "sdk/index.mjs",
    "sdk/index.d.mts",
    "sdk/resolution.mjs",
    "sdk/resolution.d.mts",
    "sdk/layout.mjs",
    "sdk/frame-rate.mjs",
    "sdk/protocol.mjs",
)
EXTRA_FILES = (
    "index.html",
    "examples/index.html",
    "examples/pages-demo.mjs",
)


def download(relative: str, destination: Path) -> tuple[int, str]:
    request = urllib.request.Request(BASE + relative, headers={"User-Agent": USER_AGENT})
    last_error = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 200:
                    raise RuntimeError(f"{relative}: HTTP {response.status}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(destination.name + ".part")
                digest = hashlib.sha256()
                size = 0
                with temporary.open("wb") as stream:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        stream.write(block)
                        digest.update(block)
                        size += len(block)
                os.replace(temporary, destination)
                return size, digest.hexdigest()
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(1 + attempt)
    raise RuntimeError(f"Could not download {relative}: {last_error}") from last_error


def renderer_source(item: dict) -> str:
    """Accept legacy renderer paths or the exact same-site hashed WASM URL."""
    name = item['path']
    if (not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*', name)
            or any(part in ('.', '..') for part in name.split('/'))):
        raise ValueError(f"Unsafe manifest path: {name}")
    url = item.get('url')
    if not url or url == name or url == './' + name:
        return 'renderer/' + name
    digest = item['sha256']
    if (name.endswith('.wasm') and re.fullmatch(r'[0-9a-f]{64}', digest)
            and url == f'../wasm/{digest}.wasm'):
        return f'wasm/{digest}.wasm'
    raise ValueError(f"Unexpected renderer URL for {name}")


def install_renderer_file(item: dict, root: Path) -> list[dict]:
    """Keep local SDK lookups and the upstream manifest's URLs both valid."""
    source = renderer_source(item)
    local = 'renderer/' + item['path']
    root = root.resolve()
    for key in (source, local):
        if root not in (root / key).resolve().parents:
            raise ValueError(f"Unsafe manifest path: {key}")
    target = root / source
    # Check bytes before replacing a previously working runtime.
    stage = target.with_name(target.name + '.pending')
    try:
        size, digest = download(source, stage)
        if size != item['byteSize'] or digest != item['sha256']:
            raise ValueError(f"Renderer identity mismatch: {item['path']}")
        os.replace(stage, target)
    finally:
        stage.unlink(missing_ok=True)
    paths = [source]
    if local != source:
        alias = root / local
        alias.parent.mkdir(parents=True, exist_ok=True)
        tmp = alias.with_name(alias.name + '.pending')
        try:
            tmp.unlink(missing_ok=True)
            try:
                os.link(target, tmp)
            except OSError:
                shutil.copyfile(target, tmp)
            os.replace(tmp, alias)
        finally:
            tmp.unlink(missing_ok=True)
        paths.append(local)
    return [{"path": path, "byteSize": size, "sha256": digest} for path in paths]


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    manifest_name = "renderer/artifact-manifest.json"
    manifest_path = DEST / manifest_name
    size, digest = download(manifest_name, manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    entries = [{"path": manifest_name, "byteSize": size, "sha256": digest}]
    for item in manifest["files"]:
        name = item.get("path")
        if not isinstance(name, str) or name.endswith((".br", ".gz")):
            continue
        entries.extend(install_renderer_file(item, DEST))

    for name in (*SDK_FILES, *EXTRA_FILES):
        target = DEST / name
        size, digest = download(name, target)
        entries.append({"path": name, "byteSize": size, "sha256": digest})

    identity = json.loads((DEST / "renderer" / "build-identity.json").read_text(encoding="utf-8"))
    metadata = {
        "schema": "maigo-miaview-local/1",
        "source": BASE,
        "repository": "https://github.com/Team-MiaCode/MiaView_Web",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "build": identity,
        "files": sorted(entries, key=lambda item: item["path"]),
    }
    (DEST / "MIAVIEW_LOCAL.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    total = sum(item["byteSize"] for item in entries)
    print(f"Saved {len(entries)} files ({total} bytes) to {DEST}")


if __name__ == "__main__":
    main()
