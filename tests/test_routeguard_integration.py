"""RouteGuard wired into PiCar OS: the RouteGuardMode adapter, settings, secrets and camera model
selection, with fakes only (no camera, no hardware, no network). All detections are synthetic.

server.py cannot be imported on this Windows test machine (brain -> hardware needs `pwd`, and
Flask is not in the scratch venv), so the HTTP routes are covered through the RouteGuard
controller methods they call one to one (status/start/stop/set_decision_mode/events/session_dir).
"""
from __future__ import annotations

import json
import random
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from picar_os import secrets
from picar_os.camera import Camera, select_ai_model
from picar_os.modes import Command, Sensors
from picar_os.routeguard import cloud_client
from picar_os.routeguard.contract import CLASSES, MODEL_LABELS, MODEL_RPK, THRESHOLDS_JSON, DecisionClient, \
    DecisionRequest, RawDetection
from picar_os.routeguard.mode import (CameraDetections, DetectorSource, JunctionImageClient, RouteGuard,
                                      RouteGuardMode)
from picar_os.routeguard.rules import LocalRulesClient
from picar_os.settings import SettingsStore

DT = 0.05                                    # brain loop period (20 Hz)
LINE_ON, LINE_LOST = [0, 1, 0], [0, 0, 0]


# ------------------------------------------------------------------ fakes
class FakeSource(DetectorSource):
    """Synthetic detector: one new frame per push."""

    def __init__(self) -> None:
        self.seq, self.t, self.dets = 0, 0.0, []
        self.st = {"camera": True, "model": True, "source": "routeguard", "version": "synthetic-v0",
                   "note": None, "hz": 23.0, "error": None}

    def push(self, dets: list[RawDetection], t: float) -> None:
        self.seq, self.t, self.dets = self.seq + 1, t, list(dets)

    def latest(self):
        return self.seq, self.t, list(self.dets)

    def status(self) -> dict:
        return dict(self.st)


class FakeBrain:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.modes = {"manual": SimpleNamespace(name="manual")}
        self.mode = self.modes["manual"]
        self.estop = False

    def set_mode(self, name: str) -> None:
        if self.estop and name != "manual":
            raise RuntimeError("Release the emergency stop first")
        self.mode = self.modes[name]


class SilentClient(DecisionClient):
    """A cloud mode that never answers (network down)."""

    def __init__(self, mode: str) -> None:
        self.mode, self.submitted = mode, []

    def submit(self, request, now_monotonic):
        self.submitted.append(request)

    def poll(self):
        return None, None


def det(label: str, box=(0.4, 0.3, 0.6, 0.7), score=0.9) -> RawDetection:
    return RawDetection(label, score, box)


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / "secrets.json")
    monkeypatch.delenv("ROUTEGUARD_DEVICE_TOKEN", raising=False)
    th = tmp_path / "thresholds.json"
    th.write_text(json.dumps({"detector_version": "synthetic-v0", "thresholds": {c: 0.5 for c in CLASSES}}))
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"line_speed": 50})       # the generic line speed must NOT leak into a mission
    src = FakeSource()
    rg = RouteGuard(store, src, base_dir=tmp_path / "rg", thresholds_path=th, probe=lambda url: True)
    brain = FakeBrain()
    rg.attach(brain)
    clock = {"t": 100.0}
    rg.clock = lambda: clock["t"]
    return SimpleNamespace(rg=rg, src=src, brain=brain, store=store, clock=clock, tmp=tmp_path)


def tick(e, dets=(), line=LINE_ON, distance=None, push=True) -> Command:
    """One brain tick: optionally a new detector frame, then the active mode steps."""
    e.clock["t"] += DT
    now = e.clock["t"]
    if push:
        e.src.push(list(dets), now)
    s = Sensors(now, distance, [1500, 300, 1500], list(line), False)
    mode = e.brain.mode if isinstance(e.brain.mode, RouteGuardMode) else e.rg.mode
    return mode.step(s, e.store.s)


def run(e, seconds: float, **kw) -> list[tuple[Command, str]]:
    out = []
    for _ in range(round(seconds / DT)):
        cmd = tick(e, **kw)
        out.append((cmd, e.rg.mission.state.value))
    return out


def start_following(e, mode="A") -> None:
    e.rg.start("station_b", mode)
    run(e, 0.3)
    assert e.rg.mission.state.value == "FOLLOW_ROUTE"


# ------------------------------------------------------------------ adapter
def test_idle_mode_never_moves(env):
    cmd = tick(env)
    assert cmd.speed == 0 and cmd.pan is None


def test_self_check_then_follow_with_capped_speed(env):
    env.rg.start("station_b", "A")
    assert env.brain.mode is env.rg.mode and env.rg.mission.state.value == "SELF_CHECK"
    steps = run(env, 0.5)
    assert all(c.speed == 0 for c, st in steps if st != "FOLLOW_ROUTE")
    moving = [c for c, st in steps if c.speed > 0]
    assert moving and all(c.speed == 15 for c in moving)          # rg_route_speed, not line_speed 50
    env.store.update({"rg_route_speed": 40})                      # clamped to the 25 % cap
    assert env.store.s.rg_route_speed == 25


def test_line_drift_steers_but_stays_capped(env):
    start_following(env)
    cmd = tick(env, line=[1, 1, 0])
    assert cmd.steer < 0 and 0 < cmd.speed <= 15


def test_waits_for_model_upload_and_detector(env):
    env.src.st["model"] = None                                    # network still uploading
    env.rg.start("station_b", "A")
    steps = run(env, 2.0)
    assert {st for _, st in steps} == {"SELF_CHECK"} and all(c.speed == 0 for c, _ in steps)
    assert env.rg.status()["self_check"]["model"] is None
    env.src.st["model"] = True
    run(env, 0.3)
    assert env.rg.mission.state.value == "FOLLOW_ROUTE"


def test_missing_thresholds_fail_calibration(env):
    env.rg.thresholds_path = env.tmp / "nope.json"
    env.rg.start("station_b", "A")
    run(env, 0.3)
    assert env.rg.mission.state.value == "FAULT" and "calibration" in env.rg.mission.reason


def test_yield_stops_then_resumes_after_cooldown(env):
    start_following(env)
    steps = run(env, 1.0, dets=[det("pedestrian")])
    assert "YIELD" in {st for _, st in steps}
    assert all(c.speed == 0 for c, st in steps if st != "FOLLOW_ROUTE")
    steps = run(env, 2.5)                                          # gone 1.5 s + drop window
    assert all(c.speed == 0 for c, st in steps if st != "FOLLOW_ROUTE")
    assert env.rg.mission.state.value == "FOLLOW_ROUTE" and steps[-1][0].speed == 15


def test_pedestrian_beside_route_does_not_stop(env):
    start_following(env)
    steps = run(env, 1.0, dets=[det("pedestrian", box=(0.0, 0.3, 0.1, 0.7))])
    assert {st for _, st in steps} == {"FOLLOW_ROUTE"}


def test_junction_cornerwatch_pans_left_right_then_decides(env):
    start_following(env)
    marker = det("junction", box=(0.4, 0.2, 0.6, 0.5))           # height 0.3 >= 0.2
    pans, states = [], []
    for _ in range(round(4.0 / DT)):
        cmd = tick(env, dets=[marker])
        st = env.rg.mission.state.value
        states.append(st)
        if st != "FOLLOW_ROUTE":
            assert cmd.speed == 0
            pans.append(cmd.pan)
    assert "JUNCTION" in states
    seen = [p for i, p in enumerate(pans) if i == 0 or p != pans[i - 1]]
    assert seen[:3] == [-45.0, 45.0, 0.0]                         # left, right, centre
    assert states[-1] == "FOLLOW_ROUTE"                            # mode A: both sides clear
    assert env.rg.status()["last_decision"]["action"] == "FOLLOW_ROUTE"
    assert env.rg.status()["validator"] == "ok"


def test_route_lost_creeps_backwards_within_cap(env):
    start_following(env)
    steps = run(env, 1.6, line=LINE_LOST)
    creep = [c for c, st in steps if c.speed != 0]
    assert creep and all(-7.5 <= c.speed < 0 for c in creep)      # half route speed, LineFollowMode search
    assert all(st == "FOLLOW_ROUTE" for c, st in steps if c.speed != 0)
    run(env, 0.2)
    assert env.rg.mission.state.value == "FOLLOW_ROUTE" and tick(env).speed == 15


def test_mode_b_silent_cloud_ends_in_request_help_no_fallback(env, monkeypatch):
    clients = []
    env.rg.client_factory = lambda m: clients.append(SilentClient(m)) or clients[-1]
    env.rg.start("station_b", "B")
    run(env, 0.3)
    assert env.rg.mission.state.value == "FOLLOW_ROUTE"           # network probe passed
    steps = run(env, 6.0, dets=[det("junction", box=(0.4, 0.2, 0.6, 0.5))])
    states = [st for _, st in steps]
    assert "WAIT_FOR_AI" in states and states[-1] == "REQUEST_HELP"
    assert all(c.speed == 0 for c, st in steps if st != "FOLLOW_ROUTE")
    assert len(clients) == 1 and clients[0].mode == "B" and len(clients[0].submitted) == 1
    assert env.rg.status()["validator"] == "timeout"


def test_network_probe_failure_is_a_fault(env):
    env.rg.client_factory = SilentClient
    env.rg.probe = lambda url: False
    env.rg.start("station_b", "C")
    run(env, 0.3)
    assert env.rg.mission.state.value == "FAULT" and "network" in env.rg.mission.reason


def test_synthetic_random_run_never_moves_outside_follow_route(env):
    rnd = random.Random(7)
    labels = list(CLASSES)
    env.rg.start("station_b", "A")
    for i in range(3000):
        if env.rg.mission.state.value in ("ARRIVED", "REQUEST_HELP", "FAULT") and rnd.random() < 0.05:
            env.rg.start("station_b", "A")
        dets = [det(rnd.choice(labels), box=(x := rnd.random() * 0.7, 0.2, x + 0.3, 0.2 + rnd.random() * 0.6),
                    score=rnd.random()) for _ in range(rnd.randint(0, 2))]
        cmd = tick(env, dets=dets, line=[rnd.random() < 0.3 for _ in range(3)],
                   distance=rnd.choice([None, 15.0, 80.0]))
        st = env.rg.mission.state.value
        assert cmd.speed <= 15
        if st != "FOLLOW_ROUTE":
            assert cmd.speed == 0, (i, st, cmd)


def test_decision_mode_change_only_while_stopped(env):
    env.rg.start("station_b", "A")
    with pytest.raises(RuntimeError):
        env.rg.set_decision_mode("B")
    env.rg.stop()
    assert env.brain.mode.name == "manual"
    assert env.rg.set_decision_mode("C")["selected_mode"] == "C"
    assert env.store.s.rg_decision_mode == "C"
    with pytest.raises(ValueError):
        env.rg.set_decision_mode("D")


def test_start_validation(env):
    with pytest.raises(ValueError):
        env.rg.start("station_z", "A")
    with pytest.raises(ValueError):
        env.rg.start("station_b", "X")
    with pytest.raises(ValueError, match="gateway URL"):
        env.rg.start("station_b", "B")
    env.store.update({"rg_gateway_url": "https://gw.example.net"})
    with pytest.raises(ValueError, match="device token"):
        env.rg.start("station_b", "C")
    env.brain.estop = True
    with pytest.raises(RuntimeError):
        env.rg.start("station_b", "A")
    assert env.rg.mission.state.value == "IDLE"


def test_gateway_client_built_for_b_with_junction_images(env, monkeypatch):
    monkeypatch.setenv("ROUTEGUARD_DEVICE_TOKEN", "synthetic-token-0123456789")
    env.store.update({"rg_gateway_url": "https://gw.example.net"})
    env.rg.jpeg_source = lambda: b"\xff\xd8synthetic"
    b = env.rg._client("B")
    c = env.rg._client("C")
    assert isinstance(b, JunctionImageClient) and b.mode == "B"
    assert isinstance(c, cloud_client.GatewayClient) and c.mode == "C"
    assert isinstance(env.rg._client("A"), LocalRulesClient)


def test_junction_images_never_with_pedestrians():
    class Capture(SilentClient):
        pass
    inner = Capture("B")
    client = JunctionImageClient(inner, lambda: b"jpeg")

    def req(tracks, scan=None, event="junction"):
        return DecisionRequest("r", 1, "B", event, "station_b", "JUNCTION", tracks, "v", None, True,
                               [0, 0, 0], "on_line", scan or {})
    client.submit(req([]), 0.0)
    client.submit(req([{"label": "pedestrian"}]), 0.0)
    client.submit(req([], scan={"left": [{"label": "pedestrian"}]}), 0.0)
    client.submit(req([], event="route_lost"), 0.0)
    assert [len(r.images) for r in inner.submitted] == [1, 0, 0, 0]


def test_estop_mid_mission_ends_the_mission(env):
    start_following(env)
    env.brain.estop = True
    env.brain.mode = env.brain.modes["manual"]                     # what Brain.set_estop does
    st = env.rg.status()
    assert st["state"] == "IDLE" and not st["moving"] and not st["active"]


def test_inspector_session_log_and_events_api(env):
    start_following(env)
    run(env, 1.0, dets=[det("pedestrian")])
    sid = env.rg.status()["session"]
    folder = env.tmp / "rg" / sid
    assert env.rg.inspector.background and env.rg.inspector.flush()   # the car's log writes off the loop
    assert (folder / "events.jsonl").exists() and (folder / "frames.jsonl").exists()
    frame = json.loads((folder / "frames.jsonl").read_text().splitlines()[-1])
    assert frame["session_id"] == sid and frame["detections"][0]["label"] == "pedestrian"
    events = env.rg.events(sid)
    assert any(e["state_to"] == "YIELD" for e in events)
    assert sid in env.rg.sessions()
    assert env.rg.status()["events_url"].endswith(sid)
    with pytest.raises(ValueError):
        env.rg.session_dir("../secrets")
    with pytest.raises(LookupError):
        env.rg.session_dir("20990101-000000-abcdef")


def test_frames_fed_once_per_detector_result(env):
    """The tracker counts frames: a result repeated over several brain ticks must count once."""
    start_following(env)
    tick(env, dets=[det("barrier")])
    for _ in range(10):
        tick(env, push=False)                                      # no new detector result
    assert env.rg.mission.state.value == "FOLLOW_ROUTE" and not env.rg.status()["tracks"]


def test_detector_stall_is_a_fault(env):
    start_following(env)
    run(env, 1.5, push=False)
    assert env.rg.mission.state.value == "FAULT" and env.rg.mission.reason == "detector_failure"


# ------------------------------------------------------------------ settings & secrets
def test_routeguard_settings_validation(tmp_path):
    store = SettingsStore(tmp_path / "s.json")
    s = store.s
    assert (s.rg_decision_mode, s.rg_target_station, s.rg_detector, s.rg_route_speed) == ("A", "station_b", "stock", 15)
    store.update({"rg_decision_mode": "D", "rg_detector": "yolo", "rg_target_station": "station_c",
                  "rg_gateway_url": "http://gw.example.net"})
    assert (store.s.rg_decision_mode, store.s.rg_detector, store.s.rg_target_station, store.s.rg_gateway_url) == \
        ("A", "stock", "station_b", "")
    store.update({"rg_decision_mode": "B", "rg_gateway_url": "https://gw.example.net/", "rg_route_speed": 1})
    assert (store.s.rg_decision_mode, store.s.rg_gateway_url, store.s.rg_route_speed) == \
        ("B", "https://gw.example.net", 5)
    store.update({"rg_gateway_url": "http://localhost:8000"})
    assert store.s.rg_gateway_url == "http://localhost:8000"
    store.update({"rg_gateway_url": ""})
    assert store.s.rg_gateway_url == ""


def test_device_token_secret(tmp_path, monkeypatch):
    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / "secrets.json")
    monkeypatch.delenv("ROUTEGUARD_DEVICE_TOKEN", raising=False)
    assert secrets.ENV["routeguard_device_token"] == "ROUTEGUARD_DEVICE_TOKEN"
    assert cloud_client.device_token() is None
    secrets.set_many({"routeguard_device_token": "synthetic-file-token-123"})
    assert cloud_client.device_token() == "synthetic-file-token-123"
    monkeypatch.setenv("ROUTEGUARD_DEVICE_TOKEN", "synthetic-env-token-456")
    assert cloud_client.device_token() == "synthetic-env-token-456"
    assert secrets.status()["routeguard_device_token"] is True


# ------------------------------------------------------------------ camera model selection & decoding
def test_select_ai_model(tmp_path):
    stock = tmp_path / "stock.rpk"
    stock.write_bytes(b"x")
    sel = select_ai_model("stock", True, root=tmp_path, stock_model=str(stock))
    assert sel["source"] == "stock" and sel["model"] == str(stock) and sel["note"] is None
    assert select_ai_model("stock", False, root=tmp_path, stock_model=str(stock))["model"] is None

    sel = select_ai_model("routeguard", False, root=tmp_path, stock_model=str(stock))
    assert sel["source"] == "stock" and sel["model"] == str(stock) and "not found" in sel["note"]

    (tmp_path / MODEL_RPK).parent.mkdir(parents=True)
    (tmp_path / MODEL_RPK).write_bytes(b"synthetic")
    (tmp_path / MODEL_LABELS).write_text("person\ncar\n")
    assert "expected" in select_ai_model("routeguard", True, root=tmp_path, stock_model=str(stock))["note"]

    (tmp_path / MODEL_LABELS).write_text("\n".join(CLASSES) + "\n")
    (tmp_path / THRESHOLDS_JSON).write_text(json.dumps({"detector_version": "yolo11n-synthetic"}))
    sel = select_ai_model("routeguard", True, root=tmp_path, stock_model=str(stock))
    assert (sel["source"], sel["kind"], sel["detector_version"], sel["note"]) == \
        ("routeguard", "yolo", "yolo11n-synthetic", None)
    assert sel["model"] == str(tmp_path / MODEL_RPK)


class FakeIMX:
    """Ultralytics IMX export outputs: boxes in input pixels, x first (synthetic values)."""
    network_intrinsics = None

    def __init__(self, boxes, scores, classes, size):
        self.out = [np.array([boxes], float), np.array([scores], float), np.array([classes], float)]
        self.size = size

    def get_outputs(self, metadata, add_batch=True):
        return self.out

    def get_input_size(self):
        return (640, 640)

    def convert_inference_coords(self, coords, metadata, picam):
        y0, x0, y1, x1 = coords                    # picamera2 takes (y0, x0, y1, x1) normalised
        w, h = self.size
        return x0 * w, y0 * h, (x1 - x0) * w, (y1 - y0) * h


def test_yolo_decoding_keeps_raw_boxes_down_to_the_floor():
    cam = Camera(simulate=True, ai_model="synthetic.rpk", ai_kind="yolo", ai_source="routeguard",
                 ai_threshold=0.5)
    cam._ai_labels = list(CLASSES)
    cam._ai_intr = SimpleNamespace(bbox_normalization=True, bbox_order="xy")
    boxes = [[64, 128, 192, 384], [320, 320, 640, 640], [0, 0, 64, 64]]
    cam.imx500 = FakeIMX(boxes, [0.9, 0.3, 0.2], [0, 5, 1], cam.size)
    cam._parse_ai({})
    seq, t, raw = cam.ai_raw
    assert seq == 1 and [r[0] for r in raw] == ["pedestrian", "junction"]          # 0.2 < MIN_THRESHOLD dropped
    assert [d[0] for d in cam.ai_detections] == ["pedestrian"]                      # overlay list at 0.5
    assert raw[0][2] == pytest.approx((0.1, 0.2, 0.3, 0.6))
    assert raw[1][2] == pytest.approx((0.5, 0.5, 1.0, 1.0))
    st = cam.status()["ai"]
    assert st["source"] == "routeguard" and st["kind"] == "yolo"

    src = CameraDetections(cam)
    seq, _, dets = src.latest()
    assert dets[0] == RawDetection("pedestrian", 0.9, pytest.approx((0.1, 0.2, 0.3, 0.6)))


def test_camera_detections_status():
    base = dict(available=True, error=None, ai_ok=False, imx500=object(), ai_error=None, ai_hz=0.0,
                detector_version="v", ai_note=None, ai_source="routeguard")
    assert CameraDetections(SimpleNamespace(**base)).status()["model"] is None             # uploading
    assert CameraDetections(SimpleNamespace(**{**base, "ai_ok": True})).status()["model"] is True
    assert CameraDetections(SimpleNamespace(**{**base, "imx500": None, "ai_error": "x"})).status()["model"] is False
    stock = CameraDetections(SimpleNamespace(**{**base, "ai_source": "stock", "ai_ok": True})).status()
    assert stock["model"] is False and "stock model" in stock["note"]
    assert CameraDetections(SimpleNamespace(**{**base, "available": False})).status()["camera"] is None
    assert CameraDetections(SimpleNamespace(**{**base, "available": False, "error": "x"})).status()["camera"] is False
