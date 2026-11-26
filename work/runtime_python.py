"""Resolve the interpreter used by the current installation."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def python_executable() -> Path:
    candidates = [
        Path(os.environ['MCT_PYTHON']) if os.environ.get('MCT_PYTHON') else None,
        ROOT / '.venv' / 'Scripts' / 'python.exe',
        ROOT / '.venv-5070' / 'Scripts' / 'python.exe',
        Path(sys.executable),
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError('找不到可用的 Python 解释器；请运行一键配置或设置 MCT_PYTHON')
