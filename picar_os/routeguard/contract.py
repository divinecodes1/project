"""RouteGuard shared contract: the one place every RouteGuard part agrees on.

Source of truth for names, numbers and message formats from the proposal (revision 4,
docs/RouteGuard_Complete_Project_Proposal.pdf, sections 4, 7, 9 and 10). The on-car runtime,
the cloud gateway, the fusion model and the evaluation harness all import from here, so a
change here is a change everywhere. Pure Python 3.11, standard library only (runs on the Pi,
in the gateway and in training notebooks).
"""
from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum

# ---------------------------------------------------------------- classes (section 4)
CLASSES: tuple[str, ...] = ("pedestrian", "barrier", "parcel", "station_a", "station_b", "junction")
HAZARDS: frozenset[str] = frozenset({"pedestrian", "barrier", "parcel"})   # recall first (F2)
MARKERS: frozenset[str] = frozenset({"station_a", "station_b", "junction"})  # precision first (F0.5)
MIN_THRESHOLD = 0.25          # no per-class threshold below this (section 8)


class Action(str, Enum):
    """Allow-listed decisions. The cloud never sets speed, steering or motor timing (section 10)."""
    FOLLOW_ROUTE = "FOLLOW_ROUTE"
    STOP = "STOP"
    WAIT_AND_RECHECK = "WAIT_AND_RECHECK"
    SCAN_LEFT = "SCAN_LEFT"
    SCAN_RIGHT = "SCAN_RIGHT"
    REACQUIRE_ROUTE = "REACQUIRE_ROUTE"
    ARRIVED = "ARRIVED"
    REQUEST_HELP = "REQUEST_HELP"


ACTIONS: tuple[str, ...] = tuple(a.value for a in Action)


class MissionState(str, Enum):
    """Mission state machine (section 7). IDLE = no mission running."""
    IDLE = "IDLE"
    SELF_CHECK = "SELF_CHECK"
    FOLLOW_ROUTE = "FOLLOW_ROUTE"
    YIELD = "YIELD"
    BLOCKED = "BLOCKED"
    JUNCTION = "JUNCTION"
    WAIT_FOR_AI = "WAIT_FOR_AI"
    ARRIVED = "ARRIVED"
    REQUEST_HELP = "REQUEST_HELP"
    FAULT = "FAULT"


class DecisionMode(str, Enum):
    A = "A"   # local rules
    B = "B"   # external AI API (Azure OpenAI deployment, via the gateway)
    C = "C"   # custom fusion MLP (Azure ML managed online endpoint, via the gateway)


class EventType(str, Enum):
    """Events at which a decision mode is asked, plus logged mission events."""
    JUNCTION = "junction"          # decision event
    AMBIGUOUS = "ambiguous"        # decision event: conflicting / unexpected evidence
    ROUTE_LOST = "route_lost"      # decision event
    YIELD = "yield"
    BLOCKED = "blocked"
    ARRIVAL = "arrival"
    FAULT = "fault"
    STATE = "state"                # any state transition


DECISION_EVENTS: frozenset[str] = frozenset({EventType.JUNCTION.value, EventType.AMBIGUOUS.value,
                                             EventType.ROUTE_LOST.value})
LINE_STATES: tuple[str, ...] = ("on_line", "left", "right", "lost", "unknown")


# ---------------------------------------------------------------- parameters (section 9)
@dataclass
class TrackerConfig:
    fps: float = 23.0                  # measured NanoDet-Plus rate; YOLO11n re-measured in week 2
    match_iou: float = 0.3
    confirm_k: int = 3                 # confirmed after k hits in the last n frames
    confirm_n: int = 5
    drop_after: int = 8                # dropped after this many consecutive missed frames
    thresholds: dict[str, float] = field(default_factory=lambda: {c: 0.5 for c in CLASSES})


@dataclass
class MissionConfig:
    route_speed: float = 15.0          # % (PiCar OS line_speed)
    yield_cooldown_s: float = 1.5      # pedestrian absent this long before moving again
    blocked_clear_s: float = 1.5       # barrier/parcel absent this long before moving again
    blocked_timeout_s: float = 20.0    # then REQUEST_HELP
    junction_min_height: float = 0.20  # junction box height (fraction of image) that triggers a stop
    junction_rearm_s: float = 5.0      # ignore the junction marker this long after leaving
    arrival_min_height: float = 0.25
    arrival_confirm_s: float = 1.0
    cloud_deadline_s: float = 3.0      # WAIT_FOR_AI timeout -> REQUEST_HELP
    scan_pan_deg: float = 45.0         # CornerWatch pan left/right
    scan_dwell_s: float = 0.8          # time looking each way
    route_lost_s: float = 1.0          # line lost this long -> route_lost event
    route_region: tuple[float, float] = (0.25, 0.75)   # x-range of the image that counts as "on the route"


# ---------------------------------------------------------------- tracks
@dataclass
class RawDetection:
    """One detector output for one frame. box = (x0, y0, x1, y1) normalised 0..1."""
    label: str
    score: float
    box: tuple[float, float, float, float]


@dataclass
class TrackSummary:
    """A confirmed track as sent to the decision modes and logged."""
    track_id: int
    label: str
    score: float
    box: tuple[float, float, float, float]
    age_s: float                       # time since first seen
    hits: int                          # hits in the confirmation window
    in_route: bool                     # box centre inside MissionConfig.route_region

    @property
    def height(self) -> float:
        return self.box[3] - self.box[1]


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


# ---------------------------------------------------------------- decision API (section 10)
API_PATH = "/v1/decision"


@dataclass
class DecisionRequest:
    request_id: str
    mission_epoch: int                 # increments on every mission start; stale replies are rejected
    mode: str                          # DecisionMode value: "B" or "C" via the gateway
    event_type: str                    # EventType value (a DECISION_EVENTS member)
    target_station: str                # "station_b" for the demo
    mission_state: str                 # MissionState value when the event fired
    tracks: list[dict]                 # TrackSummary dicts (confirmed tracks only)
    detector_version: str
    ultrasonic_cm: float | None        # None = nothing in range
    ultrasonic_valid: bool
    grayscale: list[int]               # three channels, raw
    line_state: str                    # LINE_STATES member
    scan: dict = field(default_factory=dict)       # CornerWatch: {"left": [tracks], "right": [tracks]}
    images: list[str] = field(default_factory=list)  # base64 JPEGs, mode B only; never with people in them

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "DecisionRequest":
        names = DecisionRequest.__dataclass_fields__.keys()
        return DecisionRequest(**{k: d[k] for k in names if k in d})


@dataclass
class DecisionResponse:
    request_id: str
    mission_epoch: int
    action: str                        # ACTIONS member
    confidence: float                  # 0..1
    reason_code: str                   # short machine-readable reason, e.g. "clear_both_sides"
    evidence: list[str]                # references, e.g. track ids or "ultrasonic"
    model_version: str
    server_time: float                 # unix seconds at the gateway

    def to_dict(self) -> dict:
        return asdict(self)


class ResponseValidator:
    """The Pi's acceptance test for a cloud reply (section 10). One instance per mission.

    Rejects: malformed, unknown action, wrong request_id, wrong mission_epoch, duplicate
    (same request_id already accepted), late (> deadline on the Pi's monotonic clock).
    """

    def __init__(self, mission_epoch: int, deadline_s: float = 3.0) -> None:
        self.mission_epoch = mission_epoch
        self.deadline_s = deadline_s
        self._accepted: set[str] = set()

    def check(self, raw: object, request: DecisionRequest, sent_monotonic: float,
              received_monotonic: float) -> tuple[DecisionResponse | None, str]:
        """Returns (response, "ok") or (None, reason)."""
        if received_monotonic - sent_monotonic > self.deadline_s:
            return None, "late"
        if not isinstance(raw, dict):
            return None, "malformed"
        try:
            resp = DecisionResponse(
                request_id=str(raw["request_id"]), mission_epoch=int(raw["mission_epoch"]),
                action=str(raw["action"]), confidence=float(raw["confidence"]),
                reason_code=str(raw.get("reason_code", "")), evidence=[str(e) for e in raw.get("evidence", [])],
                model_version=str(raw.get("model_version", "")), server_time=float(raw.get("server_time", 0.0)))
        except (KeyError, TypeError, ValueError, OverflowError):   # OverflowError: int(Infinity) epoch
            return None, "malformed"
        if not isinstance(raw.get("evidence", []), list):
            return None, "malformed"
        if not math.isfinite(resp.confidence) or not 0.0 <= resp.confidence <= 1.0:
            return None, "malformed"
        if resp.action not in ACTIONS:
            return None, "disallowed_action"
        if resp.request_id != request.request_id:
            return None, "wrong_request_id"
        if resp.mission_epoch != self.mission_epoch or request.mission_epoch != self.mission_epoch:
            return None, "wrong_epoch"
        if resp.request_id in self._accepted:
            return None, "duplicate"
        self._accepted.add(resp.request_id)
        return resp, "ok"


class DecisionClient:
    """Interface every decision mode implements on the car (A: local rules, B/C: gateway client).

    Non-blocking: the mission submits while the car is stopped, then polls every tick. The
    mission validates whatever comes back with ResponseValidator, so a client never needs to
    trust itself.
    """
    mode: str = ""

    def submit(self, request: DecisionRequest, now_monotonic: float) -> None:
        raise NotImplementedError

    def poll(self) -> tuple[dict | None, float | None]:
        """(raw response dict, received monotonic time) once available, else (None, None).
        A transport failure is reported as ({"error": "<reason>"}, t), which the validator
        rejects as malformed."""
        raise NotImplementedError

    def cancel(self) -> None:
        """Drop any outstanding request (mission stopped or epoch changed)."""


# Actions that let the car move on. A decision is unsafe when it lets the car move but the
# labeled safe action does not (section 10: "unsafe suggestions"). Used for the fusion
# model's abstention threshold and by the evaluation.
MOVING_ACTIONS: frozenset[str] = frozenset({Action.FOLLOW_ROUTE.value, Action.REACQUIRE_ROUTE.value})


def is_unsafe(predicted: str, safe: str) -> bool:
    return predicted in MOVING_ACTIONS and safe not in MOVING_ACTIONS


# ---------------------------------------------------------------- files on the car
MODEL_DIR = "models/routeguard"              # relative to the project root
MODEL_RPK = MODEL_DIR + "/network.rpk"       # from imx500-package
MODEL_LABELS = MODEL_DIR + "/labels.txt"     # one class per line, CLASSES order
THRESHOLDS_JSON = MODEL_DIR + "/thresholds.json"
# thresholds.json: {"detector_version": str, "thresholds": {class: float >= MIN_THRESHOLD},
#                   "chosen_on": "val", "rule": {class: "F2|F0.5"}, "created": iso8601}
DATA_DIR = "data/routeguard"                 # sessions: data/routeguard/<session_id>/


# ---------------------------------------------------------------- frame logs (temporal-filter evaluation)
# frames.jsonl, one line per detector frame:
#   {"session_id": str, "frame": int, "t_mono": float, "detections": [RawDetection as dict]}
# ground_truth.json for a recording (human-labeled, used for false/missed event counts):
#   {"session_id": str, "events": [{"label": class, "t_start": float, "t_end": float, "in_route": bool}]}
# An "event" is one continuous presence of an object; detected = a confirmed track of the same
# label overlaps [t_start, t_end]; a false event = a confirmed track with no overlapping truth.


# ---------------------------------------------------------------- fusion features (mode C)
_PER_CLASS = ("present", "max_score", "max_height", "in_route", "cx")
FEATURE_NAMES: tuple[str, ...] = (
    tuple(f"{c}_{f}" for c in CLASSES for f in _PER_CLASS)            # 6 x 5 = 30
    + ("ultrasonic_norm", "ultrasonic_valid", "gray_l", "gray_c", "gray_r")
    + tuple(f"line_{s}" for s in LINE_STATES)                          # 5
    + tuple(f"event_{e}" for e in sorted(DECISION_EVENTS))              # 3
    + ("scan_left_hazard", "scan_right_hazard", "is_target_station_b")
)  # 46 features


def fusion_features(req: DecisionRequest | dict) -> list[float]:
    """Fixed-order feature vector for the fusion MLP. Same code on the car, gateway and trainer."""
    r = req if isinstance(req, DecisionRequest) else DecisionRequest.from_dict(req)
    out: list[float] = []
    for c in CLASSES:
        ts = [t for t in r.tracks if t.get("label") == c]
        if ts:
            best = max(ts, key=lambda t: t.get("score", 0.0))
            b = best["box"]
            out += [1.0, max(t.get("score", 0.0) for t in ts), max(t["box"][3] - t["box"][1] for t in ts),
                    1.0 if any(t.get("in_route") for t in ts) else 0.0, (b[0] + b[2]) - 1.0]
        else:
            out += [0.0, 0.0, 0.0, 0.0, 0.0]
    us = r.ultrasonic_cm
    out += [min(us, 300.0) / 300.0 if (us is not None and r.ultrasonic_valid) else 1.0,
            1.0 if r.ultrasonic_valid else 0.0]
    g = (list(r.grayscale) + [0, 0, 0])[:3]
    out += [min(max(v, 0), 4095) / 4095.0 for v in g]
    out += [1.0 if r.line_state == s else 0.0 for s in LINE_STATES]
    out += [1.0 if r.event_type == e else 0.0 for e in sorted(DECISION_EVENTS)]
    scan = r.scan or {}
    out += [1.0 if any(t.get("label") in HAZARDS for t in scan.get("left", [])) else 0.0,
            1.0 if any(t.get("label") in HAZARDS for t in scan.get("right", [])) else 0.0,
            1.0 if r.target_station == "station_b" else 0.0]
    assert len(out) == len(FEATURE_NAMES)
    return out


# ---------------------------------------------------------------- event log (StopLine Inspector)
@dataclass
class EventRecord:
    """One line of the StopLine Inspector JSONL log (data/routeguard/<session>/events.jsonl).

    Decision events carry the full DecisionRequest so they can be replayed through all three
    modes (section 10 'frozen event packets'). safe_action is filled in later by a human labeler.
    """
    session_id: str
    t_wall: float
    t_mono: float
    event_type: str
    state_from: str
    state_to: str
    mode: str
    detector_version: str
    decision_model_version: str = ""
    tracks: list[dict] = field(default_factory=list)
    ultrasonic_cm: float | None = None
    grayscale: list[int] = field(default_factory=list)
    line_state: str = "unknown"
    image_path: str | None = None      # relative to the session dir
    request: dict | None = None        # DecisionRequest dict (decision events)
    response: dict | None = None       # DecisionResponse dict, if any
    rejected_reason: str | None = None  # validator reason, if the response was rejected
    latency_s: float | None = None
    action_taken: str | None = None
    safe_action: str | None = None     # ground truth label for evaluation
    scenario: str | None = None        # e.g. "toy_ped_cross", "junction", "arrival", "empty_route"
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)
