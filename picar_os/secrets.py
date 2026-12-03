"""Secret keys (Anthropic, Azure, RouteGuard gateway token) stored on the Pi only: data/secrets.json, mode 600.

Secrets are never returned by the API - the UI only learns whether each one is set.
Environment variables win over the file so a service unit can inject them.
"""
from __future__ import annotations

import json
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


def _path():
    # looked up at call time so tests can patch SECRETS_PATH
    return globals()["SECRETS_PATH"]


def _read() -> dict:
    try:
        data = json.loads(_path().read_text())
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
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
    """Merge keys into the file (None or "" removes a key)."""
    with _lock:
        data = _read()
        for name, value in values.items():
            if value:
                data[name] = value.strip()
            else:
                data.pop(name, None)
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(data, f)
        os.chmod(path, 0o600)


def status() -> dict[str, bool]:
    return {name: bool(get(name)) for name in ENV}
