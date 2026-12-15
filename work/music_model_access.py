"""Read-only model eligibility checks for the music assistant. No model loading."""
from __future__ import annotations

from pathlib import Path

import mct_v4_dashboard as dashboard
import mert_audio
from generation_permits import sha256, supports
from model_import import external_engine_item
from model_registry import named_models


def _choices():
    """Mirror the GUI's generation list without starting the dashboard or probing a GPU."""
    local = dashboard.transformer_checkpoints(generation_only=True)
    imported = external_engine_item((dashboard.TRANSFORMER_SCHEMA,))
    if imported and dashboard.generation_ready(imported):
        dashboard.describe_generation_modes(imported)
    else:
        imported = None
    return dashboard.add_newer_external_checkpoint(local, imported)


def _selection(path):
    # Match paths against the catalog before doing filesystem operations. A model
    # name in a training sidecar alone cannot grant an alias or default status.
    if not isinstance(path, (str, Path)) or not str(path).strip():
        raise ValueError('请明确选择双流 Transformer 检查点')
    requested = Path(path)
    if not requested.is_absolute():
        name, sep, revision = str(path).partition('@')
        matches = [row for row in named_models(dashboard.ROOT)
                   if row['model_name'].casefold() == name.casefold()
                   and (not sep or row['revision'] == revision)]
        if len(matches) > 1 and not sep:
            matches = [row for row in matches if row.get('is_default')]
        if len(matches) != 1:
            raise ValueError('请选择已登记的模型或明确指定模型修订号')
        requested = Path(matches[0]['path'])
    if requested.suffix.lower() not in ('.pt', '.pth', '.ckpt'):
        raise ValueError('请选择已登记的双流模型权重文件')
    item = next((row for row in _choices() if Path(row['path']) == requested), None)
    if not item or not dashboard.generation_ready(item):
        raise ValueError('此检查点未登记为可生成的双流 Transformer')
    # records() resolves the checkpoint. Reject a redirected file even if its
    # size matches a sidecar left behind in a different directory.
    weight, sidecar = Path(item['path']), Path(item['sidecar'])
    if (weight.parent != sidecar.parent.resolve() or sidecar.is_symlink()
            or weight.name != item['file'] or not weight.is_file()
            or weight.stat().st_size != item['size']):
        raise ValueError('双流检查点的文件与登记记录不一致')
    return item


def validated_checkpoint(path, chart_type, difficulty, mode, level) -> dict:
    """Return the GUI record. Callers verify any local MERT directory separately."""
    if chart_type not in ('dx', 'standard') or mode not in ('fit', 'audio'):
        raise ValueError('请选择有效的谱种和模式')
    try:
        if isinstance(difficulty, bool) or isinstance(level, bool):
            raise ValueError
        difficulty, level = float(difficulty), float(level)
        if not difficulty.is_integer() or not 1 <= difficulty <= 7 or not 1 <= level <= 15.9:
            raise ValueError
        difficulty = int(difficulty)
    except (ValueError, TypeError, OverflowError):
        raise ValueError('难度槽或定数超出范围') from None
    selected = _selection(path)
    key = f'{chart_type}:{mode}:d{difficulty}'
    if key not in selected.get('capabilities', ()):
        raise ValueError('当前模型不支持所选的谱种、难度槽和模式')
    if selected.get('generation_permit'):
        _, ready = dashboard.artifacts()
        planner = ready.get('checkpoint')
        if not planner or not supports(selected['path'], planner, mode, chart_type, difficulty):
            raise ValueError('预认证检查点与当前规划器或所选组合不匹配')
    return dict(selected)


# This encoder runs custom Python. Bind the small executable/configuration
# files to the bundled revision and check the large weight size without
# reading the entire 1.26 GB file just to decide whether extraction can run.
_SNAPSHOT_HASHES = {
    'config.json': 'a5b40f9db03c84f29e3114abe813a9226178d5437b517d45cd4c2924ac3d0ce0',
    'preprocessor_config.json': 'c623b903eb1967474b27522975cfb81638e265df99aa640d2c0bd87a987ab538',
    'configuration_MERT.py': 'ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03',
    'modeling_MERT.py': '6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c',
}
_WEIGHT_BYTES = 1_261_846_489


def offline_mert_ready() -> bool:
    """Only needed on a feature cache miss. Never call a downloader."""
    repo = mert_audio.MODEL_CACHE / ('models--' + mert_audio.MODEL_ID.replace('/', '--'))
    snapshot = repo / 'snapshots' / mert_audio.MODEL_REVISION
    try:
        # Hugging Face may store symlinks to its local blobs directory.
        files = {name: (snapshot / name).resolve(strict=True)
                 for name in (*_SNAPSHOT_HASHES, 'pytorch_model.bin')}
        root = repo.resolve(strict=True)
        return (all(path.is_relative_to(root) and path.is_file() for path in files.values())
                and files['pytorch_model.bin'].stat().st_size == _WEIGHT_BYTES
                and all(sha256(files[name]) == expected for name, expected in _SNAPSHOT_HASHES.items()))
    except (OSError, RuntimeError, ValueError):
        return False
