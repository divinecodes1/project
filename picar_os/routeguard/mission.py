"""RouteGuard mission state machine (proposal section 7, parameters from section 9).

Turns confirmed tracks, line state and sonar into one of: follow the line at the route speed,
creep to reacquire it, or stand still. It never steers and never drives the motors itself:
PiCar OS line following does that, under its safety layers, when this says "follow_line", and
the speed cap is an upper bound those layers may lower further. Only FOLLOW_ROUTE may output
motion; every other state outputs speed 0.

Decision modes (A local rules, B/C via the gateway) are asked only at decision events (junction,
ambiguous evidence, route lost), always while stopped, through the non-blocking DecisionClient.
Every reply goes through the contract's ResponseValidator; a rejected or missing reply ends in
REQUEST_HELP, never in a different mode (no automatic fallback, so failures stay attributable).
Every wait has a timeout that ends stopped. Pure logic with an injected clock (`now`), so the
whole table is unit-tested without hardware.

Gaps in the proposal filled here (simplest choice, see the constants below): self-check timeout,
yield timeout (= blocked timeout), how long sonar may be invalid, how often a decision may be
re-asked, how long REACQUIRE may creep, and what counts as "ambiguous" (sonar sees something
close that no confirmed hazard track explains).
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field

from .contract import (HAZARDS, MOVING_ACTIONS, Action, DecisionClient, DecisionMode, DecisionRequest,
                       EventRecord, EventType, MissionConfig, MissionState, ResponseValidator,
                       TrackSummary)
from .rules import OBSTACLE_CM

log = logging.getLogger(__name__)

S = MissionState
SELF_CHECK_TIMEOUT_S = 60.0     # IMX500 network upload measured 32-45 s
SENSOR_FAULT_S = 0.5            # sonar invalid this long while following -> FAULT (stopped meanwhile)
PAN_SETTLE_S = 0.4              # > track drop window (348 ms) so tracks from the previous view are gone
RECHECK_WAIT_S = 1.0            # WAIT_AND_RECHECK: stand still this long, then look again
MAX_RECHECKS = 3                # re-asks per stop before REQUEST_HELP
REACQUIRE_MAX_S = 2.0           # creep this long without finding the line -> REQUEST_HELP
REACQUIRE_SPEED_FACTOR = 0.5    # creep speed as a fraction of route_speed
_EPS = 1e-9                     # tick clocks: 3.4 - 2.2 < 1.2 in floating point
TERMINAL = frozenset({S.ARRIVED, S.REQUEST_HELP, S.FAULT})
BARRIERS = frozenset({"barrier", "parcel"})
_EVENT_FOR_STATE = {S.YIELD: EventType.YIELD, S.BLOCKED: EventType.BLOCKED, S.ARRIVED: EventType.ARRIVAL,
                    S.FAULT: EventType.FAULT}


@dataclass
class MissionInput:
    tracks: list[TrackSummary] = field(default_factory=list)   # confirmed tracks (Tracker.update)
    ultrasonic_cm: float | None = None                          # None = nothing in range
    ultrasonic_valid: bool = True
    grayscale: list[int] = field(default_factory=lambda: [0, 0, 0])
    line: list[int] = field(default_factory=lambda: [0, 1, 0])  # [l, c, r], 1 = tape under sensor
    detector_ok: bool = True
    # True = passed, False = failed (-> FAULT), missing/None = still running (e.g. model upload)
    self_check: dict = field(default_factory=dict)
    pan_deg: float | None = None


@dataclass
class MissionOutput:
    state: str
    drive: str = "stop"                 # "follow_line" | "stop" | "creep_reacquire"
    speed_cap: float = 0.0
    pan: float | None = None            # camera pan target in degrees (negative = left), None = no opinion
    status: str = ""
    event: str | None = None
    last_decision: dict | None = None


def line_state(line: list[int] | None) -> str:
    """Same reading of the three floor sensors as PiCar OS LineFollowMode."""
    if not line or len(line) != 3:
        return "unknown"
    left, centre, right = (bool(v) for v in line)
    if not (left or centre or right):
        return "lost"
    if centre and not (left ^ right):
        return "on_line"
    return "left" if left else "right"


class Mission:
    def __init__(self, cfg: MissionConfig, client: DecisionClient, inspector=None,
                 detector_version: str = "unknown") -> None:
        self.cfg, self.client, self.inspector = cfg, client, inspector
        self.detector_version = detector_version
        self.mode = client.mode or DecisionMode.A.value
        self.state = S.IDLE
        self.mission_epoch = 0
        self.validator: ResponseValidator | None = None
        self.target_station = "station_b"
        self.last_decision: dict | None = None
        self.reason = ""
        self._moving = False
        self._inp = MissionInput()
        self._now = 0.0
        self._reset(0.0)

    # ------------------------------------------------------------ operator API
    @property
    def moving(self) -> bool:
        return self._moving

    def set_mode(self, mode: str, client: DecisionClient | None = None) -> None:
        """Switch decision mode. Only while stopped with no decision outstanding."""
        mode = DecisionMode(mode).value
        if self._moving or self._pending is not None:
            raise RuntimeError("mode can only change while the car is stopped and not waiting for a decision")
        client = client or self.client
        if client.mode and client.mode != mode:
            raise ValueError(f"client is mode {client.mode}, not {mode}")
        if client is not self.client:
            self.client.cancel()
        self.client, self.mode = client, mode

    def start(self, target_station: str, mode: str, now: float) -> None:
        if self._moving:
            raise RuntimeError("stop the car before starting a mission")
        self.set_mode(mode)
        self.client.cancel()
        self.mission_epoch += 1
        self.validator = ResponseValidator(self.mission_epoch, self.cfg.cloud_deadline_s)
        self.target_station = target_station
        self.last_decision = None
        self._reset(now)
        self._go(S.SELF_CHECK, now, note=f"mission {self.mission_epoch} to {target_station}, mode {self.mode}")

    def stop(self, reason: str = "operator", now: float | None = None) -> None:
        """Operator stop / end of mission: back to IDLE, outstanding decision dropped."""
        now = self._now if now is None else now
        self.client.cancel()
        self._pending = None
        self._moving = False
        self._go(S.IDLE, now, note=reason)

    # ------------------------------------------------------------ tick
    def step(self, inp: MissionInput, now: float) -> MissionOutput:
        self._inp, self._now, self._event = inp, now, None
        out = self._step(inp, now)
        if out.state != S.FOLLOW_ROUTE.value:      # hard invariant: no motion outside FOLLOW_ROUTE
            out.drive, out.speed_cap = "stop", 0.0
        self._moving = out.speed_cap > 0
        out.event, out.last_decision = self._event, self.last_decision
        return out

    def _step(self, inp: MissionInput, now: float) -> MissionOutput:
        if self.state == S.IDLE:
            return self._stop_out("no mission", pan=None)
        if self.state in TERMINAL:
            return self._stop_out(self.reason)
        raw, t_recv = self.client.poll()
        if raw is not None:
            self._on_response(raw, now if t_recv is None else t_recv, now)
            if self.state in TERMINAL:
                return self._stop_out(self.reason)
        if self.state != S.SELF_CHECK and not inp.detector_ok:
            return self._end(S.FAULT, "detector_failure")
        if self._pending is not None and now - self._pending[1] > self.cfg.cloud_deadline_s:
            self._log_decision(None, "timeout", None)
            self._pending = None
            return self._end(S.REQUEST_HELP, "decision_timeout")
        return {S.SELF_CHECK: self._self_check, S.FOLLOW_ROUTE: self._follow, S.YIELD: self._yield,
                S.BLOCKED: self._blocked, S.JUNCTION: self._junction,
                S.WAIT_FOR_AI: self._wait_for_ai}[self.state](inp, now)

    # ------------------------------------------------------------ states
    def _self_check(self, inp: MissionInput, now: float) -> MissionOutput:
        required = ["camera", "model", "calibration"]
        if self.mode in (DecisionMode.B.value, DecisionMode.C.value):
            required.append("network")
        failed = [k for k in required if inp.self_check.get(k) is False]
        if failed:
            return self._end(S.FAULT, "self_check_failed:" + ",".join(failed))
        waiting = [k for k in required if inp.self_check.get(k) is not True]
        if not inp.detector_ok:
            waiting.append("detector")
        if not waiting:
            self._go(S.FOLLOW_ROUTE, now, note="self check passed")
            return self._stop_out("self check passed")
        if now - self._entered > SELF_CHECK_TIMEOUT_S:
            return self._end(S.FAULT, "self_check_timeout:" + ",".join(waiting))
        return self._stop_out("self check: waiting for " + ", ".join(waiting))

    def _follow(self, inp: MissionInput, now: float) -> MissionOutput:
        cfg = self.cfg
        if self._pending is not None:
            return self._stop_out(f"asking mode {self.mode} ({self._pending[2]})")
        if self._wait_until is not None:
            if now < self._wait_until:
                return self._stop_out("waiting, then re-check")
            self._wait_until = None
        if self._scan_plan:
            return self._run_scan(now)
        if self._hazards({"pedestrian"}):
            return self._enter_wait(S.YIELD, now)
        if self._hazards(BARRIERS):
            return self._enter_wait(S.BLOCKED, now)
        if not inp.ultrasonic_valid:
            self._us_bad_since = now if self._us_bad_since is None else self._us_bad_since
            if now - self._us_bad_since >= SENSOR_FAULT_S:
                return self._end(S.FAULT, "ultrasonic_invalid")
            return self._stop_out("ultrasonic invalid")
        self._us_bad_since = None
        if self._target_seen():
            self._arrival_since = now if self._arrival_since is None else self._arrival_since
            if now - self._arrival_since >= cfg.arrival_confirm_s:
                return self._end(S.ARRIVED, f"arrived at {self.target_station}")
            return self._stop_out(f"confirming {self.target_station}")
        self._arrival_since = None
        if now >= self._junction_rearm_until and any(
                t.label == "junction" and t.height >= cfg.junction_min_height for t in inp.tracks):
            return self._enter_junction(now)
        near = inp.ultrasonic_cm is not None and inp.ultrasonic_cm < OBSTACLE_CM
        if near and now >= self._ambiguous_rearm_until:
            return self._ask(EventType.AMBIGUOUS.value, S.FOLLOW_ROUTE, now)
        ls = line_state(inp.line)
        lost = ls in ("lost", "unknown")
        if self._reacquire_since is not None:
            if not lost:
                self._reacquire_since = None
            elif now - self._reacquire_since > REACQUIRE_MAX_S:
                return self._end(S.REQUEST_HELP, "reacquire_timeout")
            else:
                return MissionOutput(S.FOLLOW_ROUTE.value, "creep_reacquire", cfg.route_speed * REACQUIRE_SPEED_FACTOR,
                                     0.0, "reacquiring the line")
        if lost:
            self._lost_since = now if self._lost_since is None else self._lost_since
            if now - self._lost_since >= cfg.route_lost_s:
                self._lost_since = None
                return self._ask(EventType.ROUTE_LOST.value, S.FOLLOW_ROUTE, now)
            return self._stop_out("line lost")
        self._lost_since = None
        if not near:                       # moving again with a clear sonar: the re-ask budget starts over.
            self._asks = 0                 # Not while near: a mode that keeps answering FOLLOW_ROUTE with
                                           # something < OBSTACLE_CM ahead ends in REQUEST_HELP, not a loop
        return MissionOutput(S.FOLLOW_ROUTE.value, "follow_line", cfg.route_speed, 0.0, f"following ({ls})")

    def _yield(self, inp: MissionInput, now: float) -> MissionOutput:
        return self._hold(self._hazards({"pedestrian"}), self.cfg.yield_cooldown_s, now, "pedestrian")

    def _blocked(self, inp: MissionInput, now: float) -> MissionOutput:
        return self._hold(self._hazards(BARRIERS), self.cfg.blocked_clear_s, now, "obstacle")

    def _hold(self, present: list[TrackSummary], clear_s: float, now: float, what: str) -> MissionOutput:
        if present:
            self._last_seen = now
        if now - self._last_seen >= clear_s:
            self._go(S.FOLLOW_ROUTE, now, note=f"{what} gone {clear_s:.1f} s")
            return self._stop_out(f"{what} gone")
        if now - self._entered >= self.cfg.blocked_timeout_s:   # YIELD uses the same bound (proposal gap)
            return self._end(S.REQUEST_HELP, f"{self.state.value.lower()}_timeout")
        return self._stop_out(f"{what} on the route" if present else f"{what} gone, cooling down")

    def _junction(self, inp: MissionInput, now: float) -> MissionOutput:
        if self._pending is not None:
            return self._stop_out(f"asking mode {self.mode} (junction)")
        if self._wait_until is not None:
            if now < self._wait_until:
                return self._stop_out("junction: waiting, then re-scan")
            self._wait_until = None
            self._start_scan(["left", "right"], EventType.JUNCTION.value, now)
        if self._scan_plan:
            return self._run_scan(now)
        return self._ask(EventType.JUNCTION.value, S.JUNCTION, now)   # not reached in normal flow

    def _wait_for_ai(self, inp: MissionInput, now: float) -> MissionOutput:
        if self._pending is None:       # defensive: nothing to wait for is a fault in our own logic
            return self._end(S.REQUEST_HELP, "wait_without_request")
        return self._stop_out(f"waiting for mode {self.mode} ({now - self._pending[1]:.1f} s)")

    # ------------------------------------------------------------ CornerWatch
    def _enter_junction(self, now: float) -> MissionOutput:
        self._go(S.JUNCTION, now, note="junction marker")
        self._asks = 0
        self._scan = {}
        self._start_scan(["left", "right"], EventType.JUNCTION.value, now)
        return self._run_scan(now)

    def _start_scan(self, sides: list[str], event_type: str, now: float) -> None:
        pans = {"left": -self.cfg.scan_pan_deg, "right": self.cfg.scan_pan_deg}
        self._scan_plan = [(s, pans[s]) for s in sides] + [("centre", 0.0)]
        for s in sides:
            self._scan[s] = {}
        self._scan_event, self._scan_t = event_type, now

    def _run_scan(self, now: float) -> MissionOutput:
        side, pan = self._scan_plan[0]
        elapsed = now - self._scan_t + _EPS
        if side != "centre" and elapsed >= PAN_SETTLE_S:
            for t in self._inp.tracks:
                self._scan[side][t.track_id] = asdict(t)
        if elapsed >= PAN_SETTLE_S + (self.cfg.scan_dwell_s if side != "centre" else 0.0):
            self._scan_plan.pop(0)
            self._scan_t = now
            if not self._scan_plan:
                origin = S.JUNCTION if self._scan_event == EventType.JUNCTION.value else S.FOLLOW_ROUTE
                return self._ask(self._scan_event or EventType.JUNCTION.value, origin, now)
            side, pan = self._scan_plan[0]
        return self._stop_out(f"CornerWatch: looking {side}", pan=pan)

    def _scan_dict(self) -> dict:
        return {s: list(v.values()) for s, v in self._scan.items()}

    def _scan_hazards(self) -> bool:
        return any(t.get("label") in HAZARDS for v in self._scan.values() for t in v.values())

    # ------------------------------------------------------------ decisions
    def _ask(self, event_type: str, origin: MissionState, now: float) -> MissionOutput:
        self._asks += 1
        if self._asks > 1 + MAX_RECHECKS:
            return self._end(S.REQUEST_HELP, f"too_many_rechecks:{event_type}")
        inp = self._inp
        req = DecisionRequest(
            request_id=DecisionRequest.new_id(), mission_epoch=self.mission_epoch, mode=self.mode,
            event_type=event_type, target_station=self.target_station, mission_state=origin.value,
            tracks=[asdict(t) for t in inp.tracks], detector_version=self.detector_version,
            ultrasonic_cm=inp.ultrasonic_cm, ultrasonic_valid=inp.ultrasonic_valid,
            grayscale=list(inp.grayscale), line_state=line_state(inp.line), scan=self._scan_dict())
        self._pending = (req, now, event_type, origin)
        self._last_request = (req, now)
        try:
            self.client.submit(req, now)
        except Exception as e:   # noqa: BLE001 - a client bug must end stopped, not crash the loop
            log.exception("decision client submit failed")
            self._log_decision(None, f"submit_failed:{e}", None)
            self._pending = None
            return self._end(S.REQUEST_HELP, "submit_failed")
        if self.mode != DecisionMode.A.value:
            self._go(S.WAIT_FOR_AI, now, note=event_type)
        elif self.state != origin:
            self._go(origin, now, note=event_type)
        return self._stop_out(f"asking mode {self.mode} ({event_type})")

    def _on_response(self, raw: object, t_recv: float, now: float) -> None:
        pending = self._pending
        if pending is not None:
            req, sent = pending[0], pending[1]
        elif self._last_request is not None:
            req, sent = self._last_request
        else:
            self._end(S.REQUEST_HELP, "rejected:unsolicited")
            return
        resp, reason = self.validator.check(raw, req, sent, t_recv) if self.validator else (None, "no_mission")
        if pending is None and resp is not None:
            resp, reason = None, "unsolicited"
        self._pending = None
        if resp is None and isinstance(raw, dict) and raw.get("error") and "action" not in raw:
            reason = f"error:{raw['error']}"    # transport failure (timeout, http_502...), not "malformed"
        if resp is None:
            self._log_decision(raw if isinstance(raw, dict) else None, reason, None, req=req, sent=sent,
                               t_recv=t_recv)
            self._end(S.REQUEST_HELP, f"rejected:{reason}")
            return
        self._apply(resp.to_dict(), req, pending[3], t_recv - sent, now)

    def _apply(self, resp: dict, req: DecisionRequest, origin: MissionState, latency: float, now: float) -> None:
        event_type = req.event_type
        action = resp["action"]
        taken, note = action, ""
        if action in MOVING_ACTIONS and self._scan_hazards():
            taken, note = Action.WAIT_AND_RECHECK.value, "cornerwatch_veto: hazard seen while scanning"
        self._log_decision(resp, None, taken, req=req, latency=latency, note=note)
        self.last_decision = {"event_type": event_type, "action": action, "action_taken": taken,
                              "reason_code": resp.get("reason_code", ""), "confidence": resp.get("confidence"),
                              "model_version": resp.get("model_version", ""), "latency_s": latency,
                              "mode": self.mode, "note": note}
        if taken in MOVING_ACTIONS:
            if event_type == EventType.JUNCTION.value:
                self._junction_rearm_until = now + self.cfg.junction_rearm_s
            if event_type == EventType.AMBIGUOUS.value:
                self._ambiguous_rearm_until = now + self.cfg.junction_rearm_s
            self._scan = {}
            self._reacquire_since = now if taken == Action.REACQUIRE_ROUTE.value else None
            self._go(S.FOLLOW_ROUTE, now, note=f"decision {taken}")
        elif taken in (Action.STOP.value, Action.REQUEST_HELP.value):
            self._end(S.REQUEST_HELP, f"decision:{taken}")
        elif taken == Action.ARRIVED.value:
            if self._target_seen():
                self._end(S.ARRIVED, "decision:ARRIVED confirmed locally")
            else:
                self._end(S.REQUEST_HELP, "decision:ARRIVED_not_confirmed")
        elif taken == Action.WAIT_AND_RECHECK.value:
            self._wait_until = now + RECHECK_WAIT_S
            self._go(origin, now, note="wait and re-check")
        else:   # SCAN_LEFT / SCAN_RIGHT
            self._start_scan(["left" if taken == Action.SCAN_LEFT.value else "right"], event_type, now)
            self._go(origin, now, note=taken.lower())

    # ------------------------------------------------------------ helpers
    def _hazards(self, labels: set[str] | frozenset[str]) -> list[TrackSummary]:
        return [t for t in self._inp.tracks if t.label in labels and t.in_route]

    def _target_seen(self) -> bool:
        return any(t.label == self.target_station and t.height >= self.cfg.arrival_min_height
                   for t in self._inp.tracks)

    def _enter_wait(self, state: MissionState, now: float) -> MissionOutput:
        self._go(state, now)
        self._last_seen = now
        return self._stop_out(state.value.lower())

    def _stop_out(self, status: str, pan: float | None = 0.0) -> MissionOutput:
        return MissionOutput(self.state.value, "stop", 0.0, pan, status)

    def _end(self, state: MissionState, reason: str) -> MissionOutput:
        self.reason = reason
        self._pending = None
        self.client.cancel()
        self._scan_plan = []
        self._go(state, self._now, note=reason)
        return self._stop_out(reason)

    def _reset(self, now: float) -> None:
        self._entered = now
        self._pending: tuple[DecisionRequest, float, str, MissionState] | None = None
        self._last_request: tuple[DecisionRequest, float] | None = None
        self._last_seen = now
        self._junction_rearm_until = -math.inf
        self._ambiguous_rearm_until = -math.inf
        self._arrival_since: float | None = None
        self._lost_since: float | None = None
        self._us_bad_since: float | None = None
        self._reacquire_since: float | None = None
        self._wait_until: float | None = None
        self._scan_plan: list[tuple[str, float]] = []
        self._scan: dict[str, dict[int, dict]] = {}
        self._scan_event: str | None = None
        self._scan_t = now
        self._asks = 0
        self.reason = ""

    def _go(self, state: MissionState, now: float, note: str = "") -> None:
        prev = self.state
        if state != prev:
            self._entered = now
        self.state = state
        etype = _EVENT_FOR_STATE.get(state, EventType.STATE).value
        self._event = etype
        self._record(EventRecord("", time.time(), now, etype, prev.value, state.value, self.mode,
                                 self.detector_version, note=note))

    def _log_decision(self, resp: dict | None, rejected: str | None, taken: str | None, *,
                      req: DecisionRequest | None = None, sent: float | None = None,
                      t_recv: float | None = None, latency: float | None = None, note: str = "") -> None:
        if req is None and self._pending is not None:
            req, sent = self._pending[0], self._pending[1]
        if latency is None and sent is not None and t_recv is not None:
            latency = t_recv - sent
        etype = req.event_type if req else "decision"
        self._event = etype
        self._record(EventRecord(
            "", time.time(), self._now, etype, self.state.value, self.state.value, self.mode,
            self.detector_version, decision_model_version=str((resp or {}).get("model_version", "")),
            request=req.to_dict() if req else None, response=resp, rejected_reason=rejected,
            latency_s=latency, action_taken=taken, note=note))

    def _record(self, rec: EventRecord) -> None:
        inp = self._inp
        rec.tracks = [asdict(t) for t in inp.tracks]
        rec.ultrasonic_cm, rec.grayscale, rec.line_state = inp.ultrasonic_cm, list(inp.grayscale), line_state(inp.line)
        log.info("routeguard %s %s->%s %s", rec.event_type, rec.state_from, rec.state_to, rec.note)
        if self.inspector is not None:
            try:
                self.inspector.log(rec)
            except Exception:   # noqa: BLE001 - the log never stops the mission
                log.exception("inspector failed")
