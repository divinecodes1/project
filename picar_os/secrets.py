"""Secret keys (Anthropic, Azure, RouteGuard gateway token) stored on the Pi only: data/secrets.json, mode 600.

Secrets are never returned by the API - the UI only learns whether each one is set.
Environment variables win over the file so a service unit can inject them.
"""
from __future__ import annotations

import json
import logging
import os
import threading

from .settings import DATA_DIR

SECRETS_PATH = DATA_DIR / "secrets.json"
ENV = {
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "azure_ai_key": "AZURE_AI_KEY",          # Azure AI services / Speech / Vision key
    "azure_vision_key": "AZURE_VISION_KEY",  # optional separate Vision key
    "azure_maps_key": "AZURE_MAPS_KEY",
    "azure_openai_key": "AZURE_OPENAI_KEY",  # optional; defaults to the AI services key
    "routeguard_device_token": "ROUTEGUARD_DEVICE_TOKEN",  # RouteGuard gateway (modes B/C), revocable there
}
_lock = threading.Lock()
log = logging.getLogger(__name__)


def _path():
    # looked up at call time so tests can patch SECRETS_PATH
    return globals()["SECRETS_PATH"]


def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:   # corrupt / unreadable file (ValueError covers JSON + UTF-8 errors)
        log.warning("could not read the secrets file: %s", type(exc).__name__)
        return {}


def get(name: str) -> str | None:
    env = ENV.get(name)
    if env and os.environ.get(env):
        return os.environ[env]
    return _read().get(name) or None


def source(name: str) -> str | None:
    env = ENV.get(name)
    if env and os.environ.get(env):
        return "env"
    return "file" if _read().get(name) else None


def set_many(values: dict[str, str | None]) -> None:
    """Merge keys into the file (None or "" removes a key).

    Written to a mode-600 temp file, fsynced and renamed over the old file, so a power cut
    mid-write leaves either the old or the new secrets - never an empty or truncated file."""
    with _lock:
        data = _read()
        for name, value in values.items():
            value = str(value).strip() if value is not None else ""
            if value:
                data[name] = value
            else:
                data.pop(name, None)
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            tmp.unlink(missing_ok=True)       # O_EXCL below: never reuse a file someone else created
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.chmod(path, 0o600)
        _fsync_dir(path.parent)


def _fsync_dir(folder) -> None:
    """Make a rename durable (POSIX); a no-op where directories cannot be opened (Windows)."""
    try:
        fd = os.open(folder, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def status() -> dict[str, bool]:
    return {name: bool(get(name)) for name in ENV}
