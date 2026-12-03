"""Car-side client for cloud decision modes B and C (proposal section 10).

The mission submits a DecisionRequest while the car is stopped and polls every tick; the HTTP call
runs on a background thread so the control loop never blocks. The HTTP timeout equals the car's
deadline, and whatever comes back is still checked by the mission's ResponseValidator (late,
wrong epoch, duplicate, disallowed). Failures are reported as {"error": reason}, never turned into
an action, and there is no fallback to another mode: WAIT_FOR_AI simply times out to REQUEST_HELP.

Privacy (section 14): images are stripped before sending whenever a pedestrian track is present
(ahead or in a scan) and always in mode C, which does not use them. The device token is the only
credential on the car and is revocable at the gateway.
"""
from __future__ import annotations

import os
import threading
import time
from urllib.parse import urlparse

from .contract import API_PATH, DecisionClient, DecisionMode, DecisionRequest

TOKEN_SECRET = "routeguard_device_token"
TOKEN_ENV = "ROUTEGUARD_DEVICE_TOKEN"


def device_token() -> str | None:
    """PiCar OS secret store first (data/secrets.json or its env mapping), then ROUTEGUARD_DEVICE_TOKEN."""
    try:
        from .. import secrets
        tok = secrets.get(TOKEN_SECRET)
    except Exception:          # secrets store unreadable: fall back to the env var
        tok = None
    return tok or os.environ.get(TOKEN_ENV) or None


def strip_images(payload: dict) -> dict:
    """Drop images in mode C or when any pedestrian is in the tracks or scan results."""
    tracks = list(payload.get("tracks") or [])
    for side in (payload.get("scan") or {}).values():
        tracks += list(side or [])
    if payload.get("mode") != DecisionMode.B.value or any(t.get("label") == "pedestrian" for t in tracks):
        payload = {**payload, "images": []}
    return payload


class GatewayClient(DecisionClient):
    """DecisionClient for modes B/C via the RouteGuard gateway. One outstanding request at a time."""

    def __init__(self, mode: str, gateway_url: str, deadline_s: float = 3.0, token: str | None = None,
                 session=None) -> None:
        if mode not in (DecisionMode.B.value, DecisionMode.C.value):
            raise ValueError(f"GatewayClient serves modes B and C, not {mode!r}")
        self.mode = mode
        self.url = gateway_url.rstrip("/") + API_PATH
        self.deadline_s = deadline_s
        self._token = token
        self._session = session
        self._lock = threading.Lock()
        self._gen = 0                                   # bumped by submit/cancel; stale threads are ignored
        self._result: tuple[dict, float] | None = None

    def _url_error(self) -> str | None:
        u = urlparse(self.url)
        if u.scheme == "https" or (u.scheme == "http" and u.hostname in ("localhost", "127.0.0.1", "::1")):
            return None
        return "insecure_gateway_url"                   # the token must never travel in clear text

    def submit(self, request: DecisionRequest, now_monotonic: float) -> None:
        with self._lock:
            self._gen += 1
            gen, self._result = self._gen, None
        token = self._token or device_token()
        err = self._url_error() or (None if token else "no_device_token")
        if err:
            self._finish(gen, {"error": err})
            return
        payload = strip_images({**request.to_dict(), "mode": self.mode})
        threading.Thread(target=self._post, args=(gen, payload, token), daemon=True,
                         name="routeguard-gateway").start()

    def _post(self, gen: int, payload: dict, token: str) -> None:
        import requests                                  # lazy: keeps the module importable anywhere
        session = self._session or requests
        try:
            r = session.post(self.url, json=payload, timeout=self.deadline_s,
                             headers={"Authorization": f"Bearer {token}"})
        except requests.Timeout:
            self._finish(gen, {"error": "timeout"})
            return
        except requests.RequestException as exc:
            self._finish(gen, {"error": f"connection:{exc.__class__.__name__}"})
            return
        try:
            data = r.json()
        except ValueError:
            data = None
        if r.status_code != 200:
            reason = data.get("error") if isinstance(data, dict) else None
            self._finish(gen, {"error": f"http_{r.status_code}" + (f":{reason}" if reason else "")})
        elif not isinstance(data, dict):
            self._finish(gen, {"error": "bad_json"})
        else:
            self._finish(gen, data)

    def _finish(self, gen: int, data: dict) -> None:
        t = time.monotonic()
        with self._lock:
            if gen == self._gen:                         # dropped if cancelled or superseded
                self._result = (data, t)

    def poll(self) -> tuple[dict | None, float | None]:
        with self._lock:
            if self._result is None:
                return None, None
            out, self._result = self._result, None
            return out

    def cancel(self) -> None:
        with self._lock:
            self._gen += 1
            self._result = None
