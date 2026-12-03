"""Regression tests for the RouteGuard safety and consistency review. Every input here is synthetic;
no result in this file is a measurement.

Covers: inspector I/O kept off the control loop, the bounded re-ask budget near an obstacle,
transport errors logged with their reason (and counted as timeouts by the evaluation), threshold
files that would switch a class off, junction images vetoed for unconfirmed pedestrians, the
fusion trainer never reading the frozen event test split, and the gateway's provider call
running off the event loop.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from picar_os.routeguard.contract import (CLASSES, DecisionClient, DecisionRequest, EventRecord,  # noqa: E402
                                          MissionConfig, RawDetection)
from picar_os.routeguard.inspector import Inspector, load_events  # noqa: E402
from picar_os.routeguard.mission import Mission, MissionInput  # noqa: E402
from picar_os.routeguard.tracker import load_thresholds  # noqa: E402

CHECKS_OK = {"camera": True, "model": True, "calibration": True, "network": True}


class AutoClient(DecisionClient):
    """Synthetic mode B client that answers every request the same way on the next poll."""

    def __init__(self, answer: dict | None = None, mode: str = "B") -> None:
        self.mode, self.answer, self.n = mode, answer, 0
        self._out: tuple[dict, float] | None = None

    def submit(self, request: DecisionRequest, now_monotonic: float) -> None:
        self.n += 1
        raw = dict(self.answer) if self.answer and "error" in self.answer else {
            "request_id": request.request_id, "mission_epoch": request.mission_epoch,
            "action": (self.answer or {}).get("action", "FOLLOW_ROUTE"), "confidence": 0.9,
            "reason_code": "synthetic", "evidence": [], "model_version": "synthetic", "server_time": 0.0}
        self._out = (raw, now_monotonic + 0.2)

    def poll(self):
        out, self._out = self._out, None
        return out if out else (None, None)

    def cancel(self) -> None:
        self._out = None


def _mission(client: DecisionClient, inspector=None) -> Mission:
    m = Mission(MissionConfig(), client, inspector)
    m.start("station_b", client.mode, 0.0)
    m.step(MissionInput(self_check=CHECKS_OK), 0.05)
    assert m.state.value == "FOLLOW_ROUTE"
    return m


# ------------------------------------------------------------------ mission
def test_cloud_follow_route_with_obstacle_ahead_is_bounded():
    """A cloud mode that keeps answering FOLLOW_ROUTE while sonar sees something < 30 cm must end in
    REQUEST_HELP. Before the fix the re-ask budget reset on every moving tick: an endless loop with
    only the PiCar OS collision guard holding the car."""
    client = AutoClient({"action": "FOLLOW_ROUTE"})
    m = _mission(client)
    near = MissionInput(self_check=CHECKS_OK, ultrasonic_cm=22.0)
    states = []
    t = 0.05
    for _ in range(1200):                         # 60 s at 20 Hz
        t = round(t + 0.05, 6)
        out = m.step(near, t)
        states.append(out.state)
        assert out.speed_cap == 0 or out.state == "FOLLOW_ROUTE"
        if out.state == "REQUEST_HELP":
            break
    assert states[-1] == "REQUEST_HELP" and m.reason.startswith("too_many_rechecks:ambiguous")
    assert client.n == 4                          # 1 ask + MAX_RECHECKS re-asks


def test_transport_error_keeps_its_reason_and_counts_as_timeout(tmp_path):
    from evaluation.replay import Packet, live_row
    ins = Inspector(tmp_path, "sess-synthetic-err")
    m = _mission(AutoClient({"error": "timeout"}), ins)
    near = MissionInput(self_check=CHECKS_OK, ultrasonic_cm=22.0)
    for i in range(1, 6):
        m.step(near, 0.05 + 0.05 * i)
    assert m.state.value == "REQUEST_HELP" and m.reason == "rejected:error:timeout"
    rec = [r for r in load_events(ins.events_path) if r.request][0]
    assert rec.rejected_reason == "error:timeout" and rec.action_taken is None
    row = live_row(Packet("sess-synthetic-err", rec, DecisionRequest.from_dict(rec.request), "STOP", None))
    assert row["timeout"] is True and row["effective_action"] == "REQUEST_HELP"


# ------------------------------------------------------------------ inspector
def test_background_inspector_never_blocks_the_caller(tmp_path):
    def slow_jpeg() -> bytes:
        time.sleep(0.3)                            # an SD-card stall / slow encode
        return b"\xff\xd8synthetic\xff\xd9"
    ins = Inspector(tmp_path, "sess-synthetic-bg", jpeg_source=slow_jpeg, background=True)
    t0 = time.perf_counter()
    ins.log(EventRecord("", 1.0, 2.0, "yield", "FOLLOW_ROUTE", "YIELD", "A", "v"))
    ins.log_frame(1, 2.0, [RawDetection("pedestrian", 0.8, (0.4, 0.3, 0.6, 0.7))])
    assert time.perf_counter() - t0 < 0.1
    assert ins.flush(5.0)
    events = load_events(ins.events_path)
    assert events[0].event_type == "yield" and events[0].image_path == "images/00001.jpg"
    assert json.loads(ins.frames_path.read_text().splitlines()[0])["frame"] == 1
    ins.close()


def test_background_inspector_drops_instead_of_blocking_when_full(tmp_path):
    ins = Inspector(tmp_path, "sess-synthetic-full", jpeg_source=lambda: time.sleep(0.3) or b"x",
                    background=True, max_queue=1)
    t0 = time.perf_counter()
    for i in range(3):
        ins.log(EventRecord("", 0.0, float(i), "state", "A", "B", "A", "v"))
    assert time.perf_counter() - t0 < 0.1 and ins.dropped >= 1
    assert ins.flush(5.0)


# ------------------------------------------------------------------ thresholds
@pytest.mark.parametrize("bad", [1.5, 1.0, float("inf"), float("nan")])
def test_threshold_that_disables_a_class_fails_closed(tmp_path, bad):
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps({"detector_version": "synthetic", "thresholds": {"barrier": 0.6, "pedestrian": bad}}))
    version, th = load_thresholds(p)
    assert version == "unknown"                    # -> SELF_CHECK calibration fails -> FAULT
    assert th == {c: 0.5 for c in CLASSES}        # never a half-read file


# ------------------------------------------------------------------ privacy (section 14)
def test_junction_image_vetoed_by_pedestrian_candidates():
    from picar_os.routeguard.mode import JunctionImageClient

    class Capture(AutoClient):
        def __init__(self):
            super().__init__(mode="B")
            self.sent: list[DecisionRequest] = []

        def submit(self, request, now_monotonic):
            self.sent.append(request)

    def req() -> DecisionRequest:
        return DecisionRequest("r", 1, "B", "junction", "station_b", "JUNCTION", [], "v", None, True,
                               [0, 0, 0], "on_line", {"left": [], "right": []})

    def broken() -> bool:
        raise RuntimeError("synthetic failure")
    inner = Capture()
    for people in (lambda: False, lambda: True, broken):
        JunctionImageClient(inner, lambda: b"jpeg", people).submit(req(), 0.0)
    assert [len(r.images) for r in inner.sent] == [1, 0, 0]


def test_routeguard_pedestrian_candidate_sees_unconfirmed_and_raw(tmp_path, monkeypatch):
    from picar_os import secrets
    from picar_os.routeguard.mode import DetectorSource, JunctionImageClient, RouteGuard
    from picar_os.settings import SettingsStore

    class Source(DetectorSource):
        dets: list[RawDetection] = []

        def latest(self):
            return 1, 0.0, list(self.dets)

    monkeypatch.setattr(secrets, "SECRETS_PATH", tmp_path / "secrets.json")
    monkeypatch.setenv("ROUTEGUARD_DEVICE_TOKEN", "synthetic-token-0123456789")
    store = SettingsStore(tmp_path / "settings.json")
    store.update({"rg_gateway_url": "https://gw.example.net"})
    src = Source()
    rg = RouteGuard(store, src, base_dir=tmp_path / "rg", thresholds_path=tmp_path / "none.json",
                    jpeg_source=lambda: b"jpeg", clock=lambda: 1.0)
    client = rg._client("B")
    assert isinstance(client, JunctionImageClient) and client.people_fn == rg._pedestrian_candidate
    assert not rg._pedestrian_candidate()
    src.dets = [RawDetection("pedestrian", 0.3, (0.0, 0.2, 0.1, 0.9))]   # below the class threshold
    assert rg._pedestrian_candidate()
    src.dets = []
    rg.tracker.update([RawDetection("pedestrian", 0.9, (0.0, 0.2, 0.1, 0.9))], 1.0)  # 1 hit: unconfirmed
    assert rg.tracker.update([], 1.05) == [] and rg._pedestrian_candidate()


# ------------------------------------------------------------------ fusion training (section 10 leakage)
def _labeled_event(session: str, i: int) -> dict:
    req = DecisionRequest(f"{session}-{i}", 1, "A", "junction" if i % 2 else "route_lost", "station_b",
                          "JUNCTION", [], "synthetic", 20.0 + i, True, [1000, 300, 1000], "on_line",
                          {"left": [], "right": []})
    rec = EventRecord(session, 0.0, float(i), req.event_type, "JUNCTION", "JUNCTION", "A", "synthetic",
                      request=req.to_dict(), safe_action="FOLLOW_ROUTE" if i % 2 else "STOP")
    return rec.to_dict()


def test_fusion_trainer_never_reads_test_split(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    sys.path.insert(0, str(ROOT / "cloud" / "fusion"))
    import train
    events = tmp_path / "events.jsonl"
    events.write_text("\n".join(json.dumps(_labeled_event(s, i)) for s in ("s0", "s1", "s2", "s3")
                                for i in range(10)) + "\n")
    split = tmp_path / "event_split.json"
    split.write_text(json.dumps({"test": ["s3"], "dev": ["s0", "s1", "s2"]}))
    held = [0]
    _, y, groups, _ = train.load_events([events], train.held_out_sessions(split), held)
    assert len(y) == 30 and "s3" not in set(groups.tolist()) and held[0] == 10
    meta = train.train([str(events)], tmp_path / "m", epochs=2, patience=1, folds=3, min_events=4, split=split)
    assert meta["trained_on"]["n_events"] == 30 and meta["test_split"]["held_out_events"] == 10
    meta = train.train([str(events)], tmp_path / "m2", epochs=2, patience=1, folds=3, min_events=4,
                       split=tmp_path / "missing.json")
    assert meta["trained_on"]["n_events"] == 40 and meta["test_split"]["file"] is None


# ------------------------------------------------------------------ gateway
def test_gateway_provider_runs_off_the_event_loop(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    sys.path.insert(0, str(ROOT / "cloud" / "gateway"))
    import app as gateway
    token = "synthetic-device-token"
    monkeypatch.setenv("GATEWAY_DEVICE_TOKENS_SHA256", hashlib.sha256(token.encode()).hexdigest())
    seen = {}

    class Provider:
        name = "synthetic"

        def decide(self, req, timeout_s):
            try:
                asyncio.get_running_loop()
                seen["on_loop"] = True
            except RuntimeError:
                seen["on_loop"] = False
            return {"action": "WAIT_AND_RECHECK", "confidence": 0.5, "reason_code": "synthetic", "evidence": []}

    client = TestClient(gateway.create_app({"B": Provider()}))
    req = DecisionRequest("rid-1", 3, "B", "junction", "station_b", "JUNCTION", [], "synthetic", 50.0, True,
                          [1000, 300, 1000], "on_line", {"left": [], "right": []})
    r = client.post("/v1/decision", json=req.to_dict(), headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 200 and r.json()["action"] == "WAIT_AND_RECHECK"
    assert seen["on_loop"] is False
