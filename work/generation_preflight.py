"""Cheap generation-entry checks before any output, pause or GPU work."""
from collections import OrderedDict
import json
from pathlib import Path
import re
from threading import RLock


_MODEL_DIGESTS = OrderedDict()
_DIGEST_LOCK = RLock()


def _json_file(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'本地 MERT 模型文件缺失或无效：{path.name}') from exc
    if not isinstance(value, dict):
        raise ValueError(f'本地 MERT 模型文件必须是 JSON 对象：{path.name}')
    return value


def _model_files(folder):
    # Match the existing MERT fingerprint exactly, including any custom model
    # Python code and tokenizer/processor files, while ignoring runtime caches.
    files = []
    for path in sorted(folder.rglob('*'), key=lambda item: item.as_posix()):
        relative = path.relative_to(folder)
        if any(part.startswith('.') or part == '__pycache__' for part in relative.parts):
            continue
        if path.is_file():
            stat = path.stat()
            files.append((relative.as_posix(), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(files)


def _check_weights(folder):
    if any((folder / name).is_file() and (folder / name).stat().st_size > 0
           for name in ('pytorch_model.bin', 'model.safetensors')):
        return
    for name in ('pytorch_model.bin.index.json', 'model.safetensors.index.json'):
        path = folder / name
        if not path.is_file():
            continue
        mapping = _json_file(path).get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f'本地 MERT 权重索引为空或无效：{name}')
        if not all(isinstance(shard, str) for shard in mapping.values()):
            raise ValueError(f'本地 MERT 权重索引无效：{name}')
        for shard in set(mapping.values()):
            target = (folder / shard).resolve()
            if not target.is_relative_to(folder) or not target.is_file() or target.stat().st_size == 0:
                raise ValueError(f'本地 MERT 权重分片缺失或无效：{shard}')
        return
    raise ValueError('本地 MERT 模型目录缺少可读取的 PyTorch 权重')


def generation_mert_model(selected, raw):
    """Validate the selected checkpoint's encoder without loading a model.

    Called only on Start, never by the two-second status refresh. Large weight
    files are hashed once per unchanged directory inventory in this process.
    The extractor still verifies its own content-bound contract at inference.
    """
    expected = selected.get('mert_local_model_sha256')
    raw = str(raw or '').strip()
    if not expected:
        if raw:
            raise ValueError('此检查点使用官方 MERT，请留空本地模型目录')
        return None
    if not isinstance(expected, str) or not re.fullmatch('[0-9a-f]{64}', expected):
        raise ValueError('检查点的本地 MERT 内容摘要无效，请刷新模型列表')
    if not raw:
        raise ValueError('请选择此检查点训练时使用的本地 MERT 模型目录')
    folder = Path(raw).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError('本地 MERT 模型目录不存在')
    try:
        _json_file(folder / 'config.json')
        _json_file(folder / 'preprocessor_config.json')
        _check_weights(folder)
        with _DIGEST_LOCK:
            inventory = _model_files(folder)
            key = (str(folder), inventory)
            digest = _MODEL_DIGESTS.get(key)
            if digest is None:
                from mert_audio import _local_model_sha256
                digest = _local_model_sha256(folder)
                if _model_files(folder) != inventory:
                    raise ValueError('本地 MERT 模型目录在检查期间发生变化，请稍后重试')
                # Keep one current version per directory and bound cache size.
                for old in tuple(_MODEL_DIGESTS):
                    if old[0] == str(folder):
                        _MODEL_DIGESTS.pop(old)
                _MODEL_DIGESTS[key] = digest
                while len(_MODEL_DIGESTS) > 8:
                    _MODEL_DIGESTS.popitem(last=False)
            else:
                _MODEL_DIGESTS.move_to_end(key)
    except OSError as exc:
        raise ValueError('无法读取本地 MERT 模型目录，请检查文件权限和完整性') from exc
    if digest != expected:
        raise ValueError('本地 MERT 模型目录的内容摘要与检查点不一致，请选择训练时使用的目录')
    return folder
