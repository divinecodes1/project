"""RouteGuard decision gateway (proposal section 10): POST /v1/decision for modes B and C.

The car holds only a revocable device token; provider keys stay here, in App Service settings.
The gateway checks the token, validates the request against the shared contract, routes mode B
to the Azure OpenAI deployment and mode C to the fusion endpoint, and returns one allow-listed
action. It never invents an action: any provider error, timeout or malformed answer becomes an
HTTP 5xx with a reason, which the car treats as "no decision" (WAIT_FOR_AI times out to
REQUEST_HELP). There is no fallback between modes, so failures stay attributable.

Env (all set as app settings, never in code):
  GATEWAY_DEVICE_TOKENS_SHA256   comma-separated sha256 hex of valid device tokens (remove one to revoke)
  AZURE_OPENAI_ENDPOINT          e.g. https://picar-os-ai-042c.openai.azure.com
  AZURE_OPENAI_KEY               Azure OpenAI / AI services key
  AZURE_OPENAI_DEPLOYMENT        default "picar-vla"
  AZUREML_ENDPOINT_URL           fusion endpoint scoring URI (mode C)
  AZUREML_ENDPOINT_KEY           fusion endpoint key
  GATEWAY_PROVIDER_TIMEOUT_S     default 2.5 (below the car's 3 s deadline)
  GATEWAY_PRICE_IN_PER_1M_USD, GATEWAY_PRICE_OUT_PER_1M_USD   optional, for the cost log field
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import os
import time
from typing import Any, Callable

import requests
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from picar_os.routeguard.contract import (ACTIONS, API_PATH, CLASSES, DECISION_EVENTS, LINE_STATES,
                                          DecisionMode, DecisionRequest, DecisionResponse, MissionState,
                                          fusion_features)

log = logging.getLogger("routeguard.gateway")
MAX_IMAGES = 4
MAX_IMAGE_B64 = 400_000          # ~300 KB JPEG; low-detail images need far less
MAX_BODY_BYTES = MAX_IMAGES * MAX_IMAGE_B64 + 256_000   # images + generous room for the JSON around them
MAX_TRACKS = 64                  # per list (ahead, scan left, scan right); a real frame has a handful
MAX_STR = 64                     # request_id, detector_version, track ids
TARGET_STATIONS = ("station_a", "station_b")


class ProviderError(Exception):
    """A provider failed; the gateway answers 502 (or 504 on timeout) and never an action."""

    def __init__(self, reason: str, timeout: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.timeout = timeout


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


# ---------------------------------------------------------------- request validation
def validate_request(body: Any) -> tuple[DecisionRequest | None, str]:
    """Strict check of the contract's DecisionRequest. Returns (request, "ok") or (None, reason)."""
    if not isinstance(body, dict):
        return None, "body_not_object"
    required = [k for k, f in DecisionRequest.__dataclass_fields__.items() if k not in ("scan", "images")]
    missing = [k for k in required if k not in body]
    if missing:
        return None, "missing:" + ",".join(missing)
    try:
        req = DecisionRequest.from_dict(body)
    except TypeError:
        return None, "bad_fields"
    if not isinstance(req.request_id, str) or not 0 < len(req.request_id) <= 64:
        return None, "bad_request_id"
    if not isinstance(req.mission_epoch, int) or isinstance(req.mission_epoch, bool):
        return None, "bad_mission_epoch"
    if req.mode not in (DecisionMode.B.value, DecisionMode.C.value):
        return None, "bad_mode"
    if req.event_type not in DECISION_EVENTS:
        return None, "bad_event_type"
    if req.mission_state not in {s.value for s in MissionState}:
        return None, "bad_mission_state"
    if req.line_state not in LINE_STATES:
        return None, "bad_line_state"
    if not isinstance(req.target_station, str) or not isinstance(req.detector_version, str)             or len(req.detector_version) > MAX_STR:
        return None, "bad_strings"
    if req.target_station not in TARGET_STATIONS:     # free text here would go straight into the prompt
        return None, "bad_target_station"
    if not isinstance(req.ultrasonic_valid, bool):
        return None, "bad_ultrasonic_valid"
    if req.ultrasonic_cm is not None and (isinstance(req.ultrasonic_cm, bool) or not isinstance(req.ultrasonic_cm, (int, float))
                                          or not math.isfinite(req.ultrasonic_cm)):
        return None, "bad_ultrasonic_cm"
    if (not isinstance(req.grayscale, list) or len(req.grayscale) != 3
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                       for v in req.grayscale)):
        return None, "bad_grayscale"
    if not isinstance(req.scan, dict) or set(req.scan) - {"left", "right"}:
        return None, "bad_scan"
    for tracks in [req.tracks, *req.scan.values()]:
        if not isinstance(tracks, list) or len(tracks) > MAX_TRACKS or not all(_track_ok(t) for t in tracks):
            return None, "bad_tracks"
    if not isinstance(req.images, list) or len(req.images) > MAX_IMAGES or not all(
            isinstance(i, str) and 0 < len(i) <= MAX_IMAGE_B64 for i in req.images):
        return None, "bad_images"
    return req, "ok"


def _num_ok(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _track_ok(t: Any) -> bool:
    if not isinstance(t, dict) or t.get("label") not in CLASSES:
        return False
    box, score = t.get("box"), t.get("score")
    tid, age = t.get("track_id"), t.get("age_s", 0)
    # track_id and age_s are written into the model prompt: short, plain values only
    if tid is not None and not (_num_ok(tid) or (isinstance(tid, str) and len(tid) <= MAX_STR)):
        return False
    if not _num_ok(age):
        return False
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(_num_ok(v) for v in box)
            and _num_ok(score))


def has_pedestrian(req: DecisionRequest) -> bool:
    """Privacy rule (section 14): no image is sent to a provider when a person may be in view."""
    scan_tracks = [t for ts in req.scan.values() for t in ts]
    return any(t.get("label") == "pedestrian" for t in req.tracks + scan_tracks)


# ---------------------------------------------------------------- mode B: Azure OpenAI
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": list(ACTIONS)},
        "confidence": {"type": "number"},
        "reason_code": {"type": "string"},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["action", "confidence", "reason_code", "evidence"],
    "additionalProperties": False,
}

# Kept plain and calm on purpose: Azure's prompt shield blocked an earlier all-caps "override" wording.
SYSTEM_PROMPT = (
    "You help a small toy delivery robot choose its next step. The robot is a SunFounder PiCar-X "
    "following a taped line on a tabletop route to a target station. It has stopped at an event and "
    "waits for your suggestion. It has a forward camera with an object detector, one forward "
    "ultrasonic sensor and three downward grayscale line sensors.\n"
    "Choose exactly one action from this list; no other actions exist:\n"
    "FOLLOW_ROUTE: continue along the line.\n"
    "STOP: stay stopped.\n"
    "WAIT_AND_RECHECK: stay stopped for a moment and look again.\n"
    "SCAN_LEFT / SCAN_RIGHT: turn the camera to look left or right before deciding.\n"
    "REACQUIRE_ROUTE: search for the lost line slowly.\n"
    "ARRIVED: the target station is reached.\n"
    "REQUEST_HELP: ask a person to help.\n"
    "You do not control speed, steering or timing; the robot's own safety layer checks every "
    "suggestion. Only suggest moving on when the route ahead looks clear. When the evidence is "
    "unclear, prefer WAIT_AND_RECHECK or REQUEST_HELP. Give a confidence between 0 and 1, a short "
    "snake_case reason_code, and evidence as short references such as track ids or \"ultrasonic\"."
)


def describe(req: DecisionRequest) -> str:
    """Plain-text description of the event for the model (no images, no secrets)."""
    def tracks_text(ts: list[dict]) -> str:
        if not ts:
            return "  none"
        return "\n".join(
            f"  track {t.get('track_id', '?')}: {t['label']} score {t['score']:.2f}, box "
            f"[{', '.join(f'{v:.2f}' for v in t['box'])}] (x0,y0,x1,y1 as image fractions), "
            f"{'inside' if t.get('in_route') else 'outside'} the route corridor, seen for {float(t.get('age_s', 0)):.1f} s"
            for t in ts)
    us = (f"{req.ultrasonic_cm:.0f} cm" if req.ultrasonic_cm is not None else "nothing in range") \
        if req.ultrasonic_valid else "no valid reading"
    lines = [
        f"Event: {req.event_type}. Mission state when it happened: {req.mission_state}.",
        f"Target station: {req.target_station}.",
        f"Line sensors: {req.line_state} (raw grayscale {list(req.grayscale)}).",
        f"Ultrasonic distance ahead: {us}.",
        f"Detector {req.detector_version}, confirmed tracks ahead:",
        tracks_text(req.tracks),
    ]
    for side in ("left", "right"):
        if side in req.scan:
            lines += [f"Camera scan to the {side}:", tracks_text(req.scan[side])]
    if req.images:
        lines.append(f"{len(req.images)} camera image(s) from this stop are attached.")
    return "\n".join(lines)


class AzureOpenAIProvider:
    name = "azure_openai"

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()

    def decide(self, req: DecisionRequest, timeout_s: float) -> dict:
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
        key = os.environ.get("AZURE_OPENAI_KEY", "")
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "picar-vla")
        if not endpoint or not key:
            raise ProviderError("mode_b_not_configured")
        content: list[dict] = [{"type": "text", "text": describe(req)}]
        for img in req.images:
            content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img,
                                                               "detail": "low"}})
        body = {"model": deployment, "max_completion_tokens": 300, "reasoning_effort": "none",
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}],
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": "routeguard_decision", "strict": True, "schema": RESPONSE_SCHEMA}}}
        url = endpoint + "/openai/v1/chat/completions"
        try:
            r = self.session.post(url, headers={"api-key": key, "Content-Type": "application/json"},
                                  json=body, timeout=timeout_s)
        except requests.Timeout as exc:
            raise ProviderError("provider_timeout", timeout=True) from exc
        except requests.RequestException as exc:
            raise ProviderError("provider_unreachable") from exc
        if r.status_code == 400 and "content_filter" in r.text:
            raise ProviderError("content_filter")
        if r.status_code == 429:
            raise ProviderError("provider_rate_limited")
        if not r.ok:
            raise ProviderError(f"provider_http_{r.status_code}")
        try:
            data = r.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "content_filter":
                raise ProviderError("content_filter")
            out = json.loads(choice["message"]["content"])
        except ProviderError:
            raise
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError("provider_malformed") from exc
        usage = data.get("usage") or {}
        out["_model_version"] = f"azure-openai:{deployment}:{data.get('model', 'unknown')}"
        out["_tokens_in"] = usage.get("prompt_tokens")
        out["_tokens_out"] = usage.get("completion_tokens")
        return out


# ---------------------------------------------------------------- mode C: fusion endpoint
class AzureMLProvider:
    name = "azureml_fusion"

    def __init__(self, session: requests.Session | None = None) -> None:
        self.session = session or requests.Session()

    def decide(self, req: DecisionRequest, timeout_s: float) -> dict:
        url = os.environ.get("AZUREML_ENDPOINT_URL", "")
        key = os.environ.get("AZUREML_ENDPOINT_KEY", "")
        if not url or not key:
            raise ProviderError("mode_c_not_configured")
        try:
            r = self.session.post(url, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                  json={"features": fusion_features(req)}, timeout=timeout_s)
        except requests.Timeout as exc:
            raise ProviderError("provider_timeout", timeout=True) from exc
        except requests.RequestException as exc:
            raise ProviderError("provider_unreachable") from exc
        if not r.ok:
            raise ProviderError(f"provider_http_{r.status_code}")
        try:
            out = r.json()
            if isinstance(out, str):          # Azure ML may JSON-encode a returned string twice
                out = json.loads(out)
            if not isinstance(out, dict) or "error" in out:
                raise ValueError
            ids = [str(t.get("track_id")) for t in req.tracks if "track_id" in t]
            return {"action": out["action"], "confidence": out["confidence"],
                    "reason_code": "fusion_abstained" if out.get("abstained") else "fusion_argmax",
                    "evidence": ids + (["ultrasonic"] if req.ultrasonic_valid else []),
                    "_model_version": "fusion-mlp:" + str(out.get("model_version", "unknown"))}
        except (ValueError, KeyError, TypeError) as exc:
            raise ProviderError("provider_malformed") from exc


# ---------------------------------------------------------------- app
def _token_ok(header: str) -> bool:
    if not header.startswith("Bearer "):
        return False
    digest = hashlib.sha256(header[7:].strip().encode()).hexdigest()
    allowed = [h.strip().lower() for h in os.environ.get("GATEWAY_DEVICE_TOKENS_SHA256", "").split(",") if h.strip()]
    # compare against every hash so timing does not reveal which one matched
    return any([hmac.compare_digest(digest, h) for h in allowed])


def _error(status: int, reason: str, req: DecisionRequest | None = None) -> JSONResponse:
    body: dict = {"error": reason}
    if req is not None:
        body.update(request_id=req.request_id, mission_epoch=req.mission_epoch)
    return JSONResponse(status_code=status, content=body)


def _cost_usd(tokens_in: int | None, tokens_out: int | None) -> float | None:
    p_in, p_out = os.environ.get("GATEWAY_PRICE_IN_PER_1M_USD"), os.environ.get("GATEWAY_PRICE_OUT_PER_1M_USD")
    if tokens_in is None or tokens_out is None or not p_in or not p_out:
        return None                     # unknown price -> not estimated, never guessed
    try:
        return (float(tokens_in) * float(p_in) + float(tokens_out) * float(p_out)) / 1e6
    except (TypeError, ValueError):     # a typo in the price setting must not fail a served decision
        return None


def create_app(providers: dict[str, Any] | None = None, clock: Callable[[], float] = time.time) -> FastAPI:
    """providers maps mode "B"/"C" to an object with decide(req, timeout_s) -> dict (tests inject fakes)."""
    providers = providers or {DecisionMode.B.value: AzureOpenAIProvider(), DecisionMode.C.value: AzureMLProvider()}
    app = FastAPI(title="RouteGuard decision gateway", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"ok": True, "modes": sorted(providers), "time": clock()}

    @app.post(API_PATH)
    async def decision(request: Request) -> JSONResponse:
        t0 = time.monotonic()
        if not _token_ok(request.headers.get("authorization", "")):
            return _error(401, "unauthorized")
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            return _error(400, "bad_content_length")
        if declared > MAX_BODY_BYTES:
            return _error(413, "body_too_large")
        raw = bytearray()
        async for chunk in request.stream():          # also bounds chunked uploads without a length
            raw += chunk
            if len(raw) > MAX_BODY_BYTES:
                return _error(413, "body_too_large")
        try:
            body = json.loads(bytes(raw))
        except (ValueError, UnicodeDecodeError):
            return _error(422, "invalid_json")
        req, why = validate_request(body)
        if req is None:
            return _error(422, why)
        record: dict = {"request_id": req.request_id, "mission_epoch": req.mission_epoch, "mode": req.mode,
                        "event_type": req.event_type, "n_tracks": len(req.tracks), "n_images": len(req.images)}
        if req.images and req.mode == DecisionMode.C.value:
            req.images = []                                  # mode C never uses images
        if req.images and has_pedestrian(req):
            log.info(json.dumps({**record, "status": 422, "reason": "images_with_pedestrian"}))
            return _error(422, "images_with_pedestrian", req)
        provider = providers.get(req.mode)
        if provider is None:
            return _error(422, "mode_unavailable", req)
        t1 = time.monotonic()
        try:
            # provider calls block (requests); off the event loop so one slow call does not stall
            # every other request and /healthz behind it
            out = await run_in_threadpool(provider.decide, req, _env_float("GATEWAY_PROVIDER_TIMEOUT_S", 2.5))
            action, conf = out["action"], float(out["confidence"])
            if action not in ACTIONS or not math.isfinite(conf):
                raise ProviderError("provider_disallowed_action" if action not in ACTIONS else "provider_malformed")
            resp = DecisionResponse(
                request_id=req.request_id, mission_epoch=req.mission_epoch, action=action,
                confidence=min(max(conf, 0.0), 1.0), reason_code=str(out.get("reason_code", ""))[:64],
                evidence=[str(e)[:64] for e in out.get("evidence", [])][:16],
                model_version=str(out.get("_model_version", provider.name)), server_time=clock())
        except ProviderError as exc:
            status = 504 if exc.timeout else 502
            log.warning(json.dumps({**record, "status": status, "reason": exc.reason,
                                    "provider_ms": round((time.monotonic() - t1) * 1000, 1),
                                    "total_ms": round((time.monotonic() - t0) * 1000, 1)}))
            return _error(status, exc.reason, req)
        except (KeyError, TypeError, ValueError):
            log.warning(json.dumps({**record, "status": 502, "reason": "provider_malformed"}))
            return _error(502, "provider_malformed", req)
        tin, tout = out.get("_tokens_in"), out.get("_tokens_out")
        log.info(json.dumps({**record, "status": 200, "action": resp.action, "confidence": resp.confidence,
                             "model_version": resp.model_version, "tokens_in": tin, "tokens_out": tout,
                             "cost_usd": _cost_usd(tin, tout),
                             "provider_ms": round((time.monotonic() - t1) * 1000, 1),
                             "total_ms": round((time.monotonic() - t0) * 1000, 1)}))
        return JSONResponse(content=resp.to_dict())

    return app


logging.basicConfig(level=os.environ.get("GATEWAY_LOG_LEVEL", "INFO"), format="%(message)s")
app = create_app()
