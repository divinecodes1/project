"""Decision mode A: local rules (proposal section 10).

The offline baseline the cloud modes are compared against, so it must be deterministic and
explainable: one reason_code per branch, evidence = the track ids / sensors that decided it. It
only ever picks from the Action allow-list; the mission and PiCar OS safety layers still apply
on top. Runs on the car, needs no network.
"""
from __future__ import annotations

import time

from .contract import (HAZARDS, Action, DecisionClient, DecisionMode, DecisionRequest, DecisionResponse,
                       EventType)

MODEL_VERSION = "rules-v1"
OBSTACLE_CM = 30.0   # sonar closer than this counts as "something ahead" (above the PiCar OS
                     # collision-guard band of 20 + 0.3 x 15 = 24.5 cm, so the rules see it first)


def _hazard_ids(tracks: list[dict], route_only: bool) -> list[str]:
    return [f"track:{t.get('track_id')}" for t in tracks
            if t.get("label") in HAZARDS and (t.get("in_route") or not route_only)]


def decide_local(req: DecisionRequest) -> DecisionResponse:
    """Deterministic rule decision for one decision event."""
    def out(action: Action, reason: str, evidence: list[str]) -> DecisionResponse:
        return DecisionResponse(req.request_id, req.mission_epoch, action.value, 1.0, reason, evidence,
                                MODEL_VERSION, time.time())

    if not req.ultrasonic_valid:
        return out(Action.REQUEST_HELP, "ultrasonic_invalid", ["ultrasonic"])
    in_route = _hazard_ids(req.tracks, route_only=True)
    scan = req.scan or {}
    left = _hazard_ids(scan.get("left", []), route_only=False)
    right = _hazard_ids(scan.get("right", []), route_only=False)
    near = req.ultrasonic_cm is not None and req.ultrasonic_cm < OBSTACLE_CM
    sonar = ["ultrasonic"] if near else []

    if req.event_type == EventType.JUNCTION.value:
        if in_route or left or right:
            return out(Action.WAIT_AND_RECHECK, "hazard_at_junction", in_route + left + right)
        if near:
            return out(Action.WAIT_AND_RECHECK, "obstacle_ahead", sonar)
        if "left" not in scan:
            return out(Action.SCAN_LEFT, "left_not_scanned", [])
        if "right" not in scan:
            return out(Action.SCAN_RIGHT, "right_not_scanned", [])
        return out(Action.FOLLOW_ROUTE, "clear_both_sides", ["scan:left", "scan:right", "ultrasonic"])
    if req.event_type == EventType.ROUTE_LOST.value:
        if in_route or near:
            return out(Action.STOP, "route_lost_hazard", in_route + sonar)
        return out(Action.REACQUIRE_ROUTE, "route_lost_clear", ["line", "ultrasonic"])
    if req.event_type == EventType.AMBIGUOUS.value:
        return out(Action.WAIT_AND_RECHECK, "ambiguous_evidence", in_route + sonar)
    return out(Action.REQUEST_HELP, "unknown_event", [])


class LocalRulesClient(DecisionClient):
    """Mode A behind the same non-blocking interface as the gateway client: the answer is ready
    on the next poll. Received time = submit time (the rules take microseconds) unless a clock
    is given."""
    mode = DecisionMode.A.value

    def __init__(self, clock=None) -> None:
        self._clock = clock
        self._ready: tuple[dict, float] | None = None

    def submit(self, request: DecisionRequest, now_monotonic: float) -> None:
        self._ready = (decide_local(request).to_dict(), now_monotonic)

    def poll(self) -> tuple[dict | None, float | None]:
        if self._ready is None:
            return None, None
        raw, t = self._ready
        self._ready = None
        return raw, (self._clock() if self._clock else t)

    def cancel(self) -> None:
        self._ready = None
