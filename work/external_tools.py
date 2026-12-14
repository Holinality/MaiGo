"""Discover and persist optional desktop tools without bundling their assets."""
from __future__ import annotations

import json
import os
from pathlib import Path


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
CONFIG = WORK / 'external_tools.json'
MIAVIEW_PLAYER = WORK / 'vendor' / 'MiaView_Web' / 'player'


def _config():
    try:
        value = json.loads(CONFIG.read_text(encoding='utf-8'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def save_miacode(path):
    candidate = Path(path).expanduser().resolve(strict=True)
    if not candidate.is_file() or candidate.name.casefold() != 'miacode.exe':
        raise ValueError('请选择 MiaCode.exe')
    WORK.mkdir(parents=True, exist_ok=True)
    temporary = CONFIG.with_suffix('.tmp')
    temporary.write_text(json.dumps({'miacode': str(candidate)}, ensure_ascii=False, indent=2),
                         encoding='utf-8')
    temporary.replace(CONFIG)
    return candidate


def find_miacode(extra=()):
    choices = []
    configured = _config().get('miacode') or os.environ.get('MIACODE_EXE')
    if configured:
        choices.append(Path(configured).expanduser())
    for tools in (ROOT / 'tools', ROOT / '.tools'):
        if tools.is_dir():
            choices.extend(sorted(tools.glob('MiaCode*/MiaCode.exe'), reverse=True))
    home = Path.home()
    desktop = home / 'Desktop'
    if desktop.is_dir():
        choices.extend(sorted(desktop.glob('miacode/*/MiaCode.exe'), reverse=True))
        choices.extend(sorted(desktop.glob('MiaCode*/MiaCode.exe'), reverse=True))
        choices.extend(sorted(desktop.glob('*/MiaCode.exe'), reverse=True))
    choices.extend(Path(path).expanduser() for path in extra)
    seen = set()
    for path in choices:
        try:
            path = path.resolve(strict=True)
        except (OSError, ValueError):
            continue
        key = str(path).casefold()
        if (key not in seen and path.is_file() and path.name.casefold() == 'miacode.exe'):
            return path
        seen.add(key)
    return None


def miaview_ready(player):
    required = ('sdk/index.mjs', 'renderer/index.html', 'renderer/build-identity.json',
                'renderer/artifact-manifest.json', 'renderer/miacode-preview.js',
                'renderer/miacode-preview.wasm')
    return all((player / name).is_file() for name in required)


def tool_status(extra=()):
    mia = find_miacode(extra)
    renderer = MIAVIEW_PLAYER / 'renderer'
    player_ready = miaview_ready(MIAVIEW_PLAYER)
    player_version = None
    try:
        identity = json.loads((renderer / 'build-identity.json').read_text(encoding='utf-8'))
        player_version = identity.get('version')
    except (OSError, ValueError):
        pass
    return {
        'miaview': {'available': player_ready, 'kind': 'bundled',
                    'label': 'MiaView Web 本地内建' if player_ready else 'MiaView Web 未保存',
                    'path': str(MIAVIEW_PLAYER) if player_ready else None,
                    'version': player_version},
        'miacode': {'available': mia is not None, 'kind': 'external',
                    'label': 'MiaCode' if mia else '未检测到 MiaCode',
                    'path': str(mia) if mia else None},
    }
