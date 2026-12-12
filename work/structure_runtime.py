"""Load the pinned structure backend without adding its tree to sys.path.

All-In-One and the NATTEN API adapter are project-specific compatibility code.
Other explicitly listed pure-Python packages are emergency fallbacks for older
portable installations; normal environment packages always take precedence.
The vendor torchaudio shim, metadata trees and debugger plugins are never used.
"""
from __future__ import annotations

import importlib
from importlib import abc, machinery, util
from pathlib import Path
import sys
import threading

VENDOR = Path(__file__).with_name('vendor-structure')
PINNED = frozenset(('allin1', 'natten'))
FALLBACK = frozenset(('antlr4', 'demucs', 'dora', 'einops', 'huggingface_hub',
                      'hydra', 'julius', 'omegaconf', 'openunmix', 'retrying',
                      'submitit', 'tqdm', 'treetable', 'yaml'))
_LOCK = threading.RLock()


def _inside(path, root):
    try:
        return Path(path).resolve().is_relative_to(root)
    except (TypeError, ValueError, OSError):
        return False


class StructureVendorFinder(abc.MetaPathFinder):
    """Resolve only allowed top-level names; child imports use package paths."""

    def __init__(self, vendor):
        self.vendor = Path(vendor).resolve()
        self._maigo_structure_vendor_path = str(self.vendor)

    def find_spec(self, fullname, path=None, target=None):
        if path is not None or fullname not in PINNED | FALLBACK:
            return None
        if fullname not in PINNED and machinery.PathFinder.find_spec(fullname) is not None:
            return None
        return machinery.PathFinder.find_spec(fullname, [str(self.vendor)])


def prepare_structure_runtime(vendor=None):
    """Configure safe lazy imports, retaining the actual torchaudio module.

    An already-imported legacy shim cannot be replaced safely: other modules
    may still retain that object. Fail with a restart instruction instead.
    """
    root = Path(vendor or VENDOR).resolve()
    with _LOCK:
        existing = sys.modules.get('torchaudio')
        origin = getattr(existing, '__file__', None) if existing is not None else None
        if existing is None:
            spec = util.find_spec('torchaudio')
            origin = getattr(spec, 'origin', None)
        if _inside(origin, root):
            raise RuntimeError('当前进程已指向旧版 vendor torchaudio 兼容模块；请重启程序，'
                               '不要在运行中的进程替换 torchaudio。')
        if any(_inside(entry or '.', root) or Path(entry or '.').resolve() == root for entry in sys.path):
            raise RuntimeError('当前进程仍含旧版 vendor-structure 搜索路径；请重启程序后重试。')
        torchaudio = importlib.import_module('torchaudio')
        if (not getattr(torchaudio, '__version__', None) or
                not callable(getattr(getattr(torchaudio, 'functional', None), 'resample', None))):
            raise RuntimeError('环境中的 torchaudio 缺少版本或 resample API；请重新配置环境。')
        for name in PINNED:
            module = sys.modules.get(name)
            if module is not None and not _inside(getattr(module, '__file__', None), root / name):
                raise RuntimeError(f'{name} 已由其他实现加载；请在新进程中使用结构分析兼容层。')
            if not (root / name / '__init__.py').is_file():
                raise RuntimeError(f'结构分析兼容层缺失：{root / name}')
        if not any(getattr(finder, '_maigo_structure_vendor_path', None) == str(root)
                   for finder in sys.meta_path):
            finder = StructureVendorFinder(root)
            position = next((i for i, value in enumerate(sys.meta_path)
                             if value is machinery.PathFinder), len(sys.meta_path))
            sys.meta_path.insert(position, finder)
        return torchaudio
