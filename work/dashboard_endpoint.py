"""Find the current version of this installation's loopback dashboard."""
from pathlib import Path
import json
import os
import socket
import urllib.error
import urllib.request

from app_version import APP_NAME, RELEASE_NAME, VERSION
from core_version import CORE_VERSION


class DashboardIdentityError(RuntimeError):
    """The loopback listener belongs to another dashboard or release."""


def preferred_port() -> int:
    return int(os.environ.get('MCT_PORT', '5070'))


def local_url(port: int) -> str:
    return f'http://127.0.0.1:{port}'


def identity_payload(root: Path, *, training_version=VERSION) -> dict:
    return {'release_root': str(root), 'app_name': APP_NAME,
            'release_name': RELEASE_NAME, 'release_version': VERSION,
            'training_release': training_version, 'core_version': CORE_VERSION,
            'comparison_preview': True}


def _same_root(payload: dict, root: Path) -> bool:
    declared = payload.get('release_root')
    if not isinstance(declared, str) or not declared:
        return False
    try:
        return Path(declared).resolve() == root.resolve()
    except (OSError, ValueError):
        return False


def validate_identity(payload: dict, root: Path) -> None:
    if not isinstance(payload, dict) or not _same_root(payload, root):
        raise DashboardIdentityError('本地服务来自其他安装目录')
    trainer = payload.get('v5') or payload.get('v4')
    version = payload.get('release_version')
    training_version = trainer.get('version') if isinstance(trainer, dict) else None
    training_release = payload.get('training_release', training_version)
    core = payload.get('core_version')
    if (version != VERSION or payload.get('release_name') != RELEASE_NAME
            or core not in (None, CORE_VERSION)
            or training_release != VERSION or training_version not in (None, VERSION)):
        reported = training_version or training_release or version or '未知'
        raise DashboardIdentityError(f'本地服务版本为 {reported}，当前版本为 {VERSION}')


_local_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def open_local(request: urllib.request.Request | str, timeout: float):
    """All dashboard traffic is loopback, including when Windows has a system proxy."""
    return _local_opener.open(request, timeout=timeout)


def _read(port: int, path: str, timeout: float) -> dict:
    with open_local(local_url(port)+path, timeout) as response:
        data = json.load(response)
    return data if isinstance(data, dict) else {}


def probe(port: int) -> dict | None:
    """Return None for a free port and an empty identity for unknown listeners."""
    # Windows may retry a refused connection longer than the connect timeout.
    # Test the same bind the server needs before identifying existing listeners.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as candidate:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            candidate.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            candidate.bind(('127.0.0.1', port))
        except OSError:
            pass
        else:
            return None
    try:
        try:
            return _read(port, '/api/identity', timeout=1.5)
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                return {}
            # Older releases only exposed identity information in /api/status.
            return _read(port, '/api/status', timeout=5)
    except (ValueError, OSError):
        return {}


def _task_active(payload: dict) -> bool:
    return any(isinstance(payload.get(key), dict) and payload[key].get('active')
               for key in ('generation', 'v3', 'v5', 'v4')) or (
        isinstance(payload.get('training'), dict)
        and payload['training'].get('state') in ('running', 'paused')
    )


def select_endpoint(root: Path, preferred: int | None = None, *, require_comparison=False) -> tuple[int, bool]:
    """Reuse this release's listener or return the first usable nearby port."""
    preferred = preferred_port() if preferred is None else preferred
    if not 1 <= preferred <= 65535:
        raise ValueError('本地服务端口超出范围')
    available = None
    for port in range(preferred, min(preferred+8, 65536)):
        state = probe(port)
        if state is None:
            if available is None:
                available = port
            continue
        try:
            validate_identity(state, root)
        except DashboardIdentityError:
            if _same_root(state, root):
                if 'release_version' in state and 'v5' not in state and 'v4' not in state:
                    try:
                        state = _read(port, '/api/status', timeout=5)
                    except (ValueError, OSError) as exc:
                        raise DashboardIdentityError('无法确认旧版后台的任务状态') from exc
                if _task_active(state):
                    raise DashboardIdentityError('旧版后台仍有任务，结束或停止任务后再启动新版')
        else:
            # Same-version dashboards can predate verified paired previews.
            # Keep the old process untouched and prefer a compatible listener.
            if require_comparison and state.get('comparison_preview') is not True:
                continue
            return port, True
    if available is None:
        raise DashboardIdentityError('没有可用的本地服务端口，可设置 MCT_PORT 后重试')
    return available, False
