"""RouteGuard on-car runtime: track filter, local rules, mission state machine, StopLine Inspector.

Pure logic with a fake clock (explicit `now` values). All detections and sensor values here are
synthetic test inputs, not recordings.
"""
from __future__ import annotations

import json
import random
from dataclasses import replace

import pytest

from picar_os.routeguard.contract import (Action, DecisionClient, DecisionRequest, EventRecord, MissionConfig,
                                          RawDetection, ResponseValidator, TrackerConfig, TrackSummary)
from picar_os.routeguard.inspector import Inspector, load_events
from picar_os.routeguard.mission import (MAX_RECHECKS, PAN_SETTLE_S, REACQUIRE_MAX_S, Mission, MissionInput,
                                         line_state)
from picar_os.routeguard.rules import LocalRulesClient, decide_local
from picar_os.routeguard.tracker import Tracker, frames_for, load_thresholds, rescale

BOX = (0.4, 0.4, 0.6, 0.6)
OK = {"camera": True, "model": True, "calibration": True, "network": True}
CFG = MissionConfig()


def det(label="pedestrian", score=0.9, box=BOX) -> RawDetection:
    return RawDetection(label, score, box)


def trk(label="pedestrian", tid=1, box=BOX, in_route=True) -> TrackSummary:
    return TrackSummary(tid, label, 0.9, box, 1.0, 5, in_route)


def inp(*tracks, **kw) -> MissionInput:
    return MissionInput(tracks=list(tracks), **kw)


JUNCTION = trk("junction", 9, (0.4, 0.3, 0.6, 0.55))       # height 0.25 >= 0.20
STATION_B = trk("station_b", 7, (0.35, 0.2, 0.65, 0.5))    # height 0.30 >= 0.25


class FakeClient(DecisionClient):
    """Scripted mode B/C client: the test decides what comes back and when."""

    def __init__(self, mode="B") -> None:
        self.mode = mode
        self.requests: list[tuple[DecisionRequest, float]] = []
        self.queue: list[tuple[dict, float]] = []
        self.cancelled = 0

    def submit(self, request, now_monotonic):
        self.requests.append((request, now_monotonic))

    def poll(self):
        return self.queue.pop(0) if self.queue else (None, None)

    def cancel(self):
        self.cancelled += 1

    def reply(self, action="FOLLOW_ROUTE", t_recv=None, **over) -> dict:
        req, sent = self.requests[-1]
        raw = {"request_id": req.request_id, "mission_epoch": req.mission_epoch, "action": action,
               "confidence": 0.9, "reason_code": "test", "evidence": [], "model_version": "fake",
               "server_time": 0.0, **over}
        self.queue.append((raw, sent + 0.5 if t_recv is None else t_recv))
        return raw


def run(m: Mission, mi: MissionInput, t0: float, t1: float, dt: float = 0.1):
    """Step from t0 to t1 inclusive; returns (last output, all outputs, last time)."""
    outs, n = [], int(round((t1 - t0) / dt))
    for i in range(n + 1):
        outs.append(m.step(mi, round(t0 + i * dt, 6)))
    return outs[-1], outs, round(t0 + n * dt, 6)


def started(mode="A", client=None, inspector=None, t=0.0) -> Mission:
    m = Mission(CFG, client or (LocalRulesClient() if mode == "A" else FakeClient(mode)), inspector)
    m.start("station_b", mode, t)
    out = m.step(inp(self_check=OK), t)
    assert out.state == "FOLLOW_ROUTE"
    return m


def to_junction_decision(m: Mission, t0: float = 1.0, mi: MissionInput | None = None) -> float:
    """Drive into a junction and through the full CornerWatch scan; returns the time of the ask."""
    mi = mi or inp(JUNCTION)
    out = m.step(mi, t0)
    assert out.state == "JUNCTION" and out.speed_cap == 0
    scan_s = 3 * PAN_SETTLE_S + 2 * CFG.scan_dwell_s
    _, outs, t = run(m, mi, t0 + 0.1, t0 + scan_s)
    assert m._pending is not None
    return t


# ================================================================== tracker
def test_k_of_n_confirmation_and_flicker():
    tr = Tracker(TrackerConfig())
    assert tr.update([det()], 0.0) == []
    assert tr.update([det()], 0.04) == []
    out = tr.update([det()], 0.09)
    assert len(out) == 1 and out[0].hits == 3 and out[0].age_s == pytest.approx(0.09)

    flick = Tracker(TrackerConfig())   # 2 hits in any 5 frames never confirms
    for i in range(20):
        assert flick.update([det()] if i % 3 == 0 else [], i * 0.04) == []

    alt = Tracker(TrackerConfig())     # hit, miss, hit, miss, hit -> 3 of 5
    outs = [alt.update([det()] if i % 2 == 0 else [], i * 0.04) for i in range(5)]
    assert [len(o) for o in outs] == [0, 0, 0, 0, 1]


def test_drop_after_consecutive_misses():
    tr = Tracker(TrackerConfig())
    for i in range(3):
        tr.update([det()], i)
    for i in range(7):                 # confirmed tracks bridge short occlusions
        assert len(tr.update([], 3 + i)) == 1
    assert tr.update([], 10) == []
    assert tr.all_tracks(10) == []


def test_threshold_floor_and_unknown_labels():
    tr = Tracker(TrackerConfig(thresholds={"pedestrian": 0.1}))
    assert tr.threshold("pedestrian") == 0.25
    for i in range(5):
        assert tr.update([det(score=0.2), det("cat", 0.99)], i) == []
    for i in range(3):
        out = tr.update([det(score=0.3)], 10 + i)
    assert len(out) == 1


def test_track_ids_stable_and_no_cross_class_matching():
    tr = Tracker(TrackerConfig())
    for i in range(5):                 # pedestrian drifting right, barrier elsewhere
        x = 0.1 + 0.02 * i
        out = tr.update([det(box=(x, 0.4, x + 0.2, 0.6)), det("barrier", box=(0.7, 0.7, 0.9, 0.9))], i)
    ids = {t.label: t.track_id for t in out}
    assert len(out) == 2 and ids["pedestrian"] != ids["barrier"]
    out2 = tr.update([det(box=(0.2, 0.4, 0.4, 0.6)), det("barrier", box=(0.7, 0.7, 0.9, 0.9))], 6)
    assert {t.label: t.track_id for t in out2} == ids

    tr2 = Tracker(TrackerConfig())     # same box, different class: two tracks, neither helps the other
    tr2.update([det("pedestrian")], 0)
    tr2.update([det("barrier")], 1)
    out = tr2.update([det("barrier")], 2)
    assert out == [] and len(tr2.all_tracks(2)) == 2


def test_in_route_and_reset():
    tr = Tracker(TrackerConfig(confirm_k=1, confirm_n=1))
    out = tr.update([det(box=(0.0, 0.4, 0.2, 0.6)), det("barrier", box=(0.4, 0.4, 0.6, 0.6))], 0)
    assert {t.label: t.in_route for t in out} == {"pedestrian": False, "barrier": True}
    tr.reset()
    assert tr.all_tracks(0) == []
    assert tr.update([det()], 1)[0].track_id == 1


def test_frames_for_and_rescale_keep_time_windows():
    assert frames_for(0.348, 23) == 8 and frames_for(0.0, 23) == 1
    c = rescale(TrackerConfig(), 46.0)
    assert (c.confirm_n, c.confirm_k, c.drop_after, c.fps) == (10, 6, 16, 46.0)
    assert c.drop_after / c.fps == pytest.approx(8 / 23)


def test_load_thresholds(tmp_path):
    v, th = load_thresholds(tmp_path / "missing.json")
    assert v == "unknown" and th["pedestrian"] == 0.5 and len(th) == 6
    p = tmp_path / "thresholds.json"
    p.write_text(json.dumps({"detector_version": "yolo11n-synthetic", "thresholds": {"pedestrian": 0.1,
                                                                                     "station_b": 0.7}}))
    v, th = load_thresholds(p)
    assert v == "yolo11n-synthetic" and th["pedestrian"] == 0.25 and th["station_b"] == 0.7
    p.write_text("{not json")
    assert load_thresholds(p)[0] == "unknown"


# ================================================================== rules (mode A)
def _req(event="junction", tracks=(), scan=None, us=100.0, valid=True) -> DecisionRequest:
    return DecisionRequest("r1", 1, "A", event, "station_b", "JUNCTION", [t.__dict__ for t in tracks], "v",
                           us, valid, [100, 100, 100], "on_line",
                           scan if scan is not None else {"left": [], "right": []})


@pytest.mark.parametrize("req,action", [
    (_req(), "FOLLOW_ROUTE"),
    (_req(scan={"left": [trk().__dict__], "right": []}), "WAIT_AND_RECHECK"),
    (_req(scan={"left": [], "right": [trk("barrier").__dict__]}), "WAIT_AND_RECHECK"),
    (_req(tracks=[trk()]), "WAIT_AND_RECHECK"),
    (_req(us=10.0), "WAIT_AND_RECHECK"),
    (_req(scan={"right": []}), "SCAN_LEFT"),
    (_req(scan={"left": []}), "SCAN_RIGHT"),
    (_req(valid=False), "REQUEST_HELP"),
    (_req("route_lost"), "REACQUIRE_ROUTE"),
    (_req("route_lost", tracks=[trk("parcel")]), "STOP"),
    (_req("route_lost", us=12.0), "STOP"),
    (_req("ambiguous"), "WAIT_AND_RECHECK"),
    (_req("something_else"), "REQUEST_HELP"),
])
def test_decide_local(req, action):
    resp = decide_local(req)
    assert resp.action == action
    assert ResponseValidator(1).check(resp.to_dict(), req, 0.0, 0.0)[1] == "ok"


def test_local_rules_client_answers_on_next_poll():
    c = LocalRulesClient()
    assert c.poll() == (None, None)
    c.submit(_req(), 5.0)
    raw, t = c.poll()
    assert raw["action"] == "FOLLOW_ROUTE" and t == 5.0
    assert c.poll() == (None, None)
    c.submit(_req(), 6.0)
    c.cancel()
    assert c.poll() == (None, None)


# ================================================================== mission: self check
def test_self_check_pass_fail_and_timeout():
    m = Mission(CFG, LocalRulesClient())
    assert m.step(inp(), 0).state == "IDLE"
    m.start("station_b", "A", 0)
    assert m.mission_epoch == 1
    assert m.step(inp(self_check={"camera": True}), 0.1).state == "SELF_CHECK"   # model still uploading
    assert m.step(inp(self_check={**OK, "camera": False}), 0.2).state == "FAULT"

    m.start("station_b", "A", 10)
    assert m.mission_epoch == 2
    assert m.step(inp(self_check={**OK, "network": False}), 10).state == "FOLLOW_ROUTE"  # A needs no network

    b = Mission(CFG, FakeClient("B"))
    b.start("station_b", "B", 0)
    assert b.step(inp(self_check={**OK, "network": None}), 1).state == "SELF_CHECK"
    assert b.step(inp(self_check={**OK, "network": None}), 61).state == "FAULT"
    assert "network" in b.reason
    b.start("station_b", "B", 100)
    assert b.step(inp(self_check=OK, detector_ok=False), 101).state == "SELF_CHECK"
    assert b.step(inp(self_check=OK), 102).state == "FOLLOW_ROUTE"


def test_follow_route_and_sensor_faults():
    m = started()
    out = m.step(inp(), 1)
    assert (out.state, out.drive, out.speed_cap, out.pan) == ("FOLLOW_ROUTE", "follow_line", 15.0, 0.0)
    assert m.step(inp(detector_ok=False), 1.1).state == "FAULT"
    assert m.step(inp(), 1.2).speed_cap == 0          # terminal until the operator acts

    m = started()
    out = m.step(inp(ultrasonic_valid=False), 1.0)
    assert out.state == "FOLLOW_ROUTE" and out.speed_cap == 0
    assert m.step(inp(ultrasonic_valid=False), 1.4).state == "FOLLOW_ROUTE"
    assert m.step(inp(ultrasonic_valid=False), 1.5).state == "FAULT"


# ================================================================== YieldSense / BLOCKED
def test_yield_cooldown_and_reset():
    m = started()
    assert m.step(inp(trk(in_route=False)), 1.0).state == "FOLLOW_ROUTE"   # off the route: no yield
    out = m.step(inp(trk()), 1.1)
    assert out.state == "YIELD" and out.event == "yield" and out.speed_cap == 0
    assert m.step(inp(trk()), 2.0).state == "YIELD"
    assert m.step(inp(), 3.49).state == "YIELD"                             # gone 1.49 s
    assert m.step(inp(trk()), 3.4999).state == "YIELD"                      # back: timer restarts
    assert m.step(inp(), 4.99).state == "YIELD"
    assert m.step(inp(), 5.0).state == "FOLLOW_ROUTE"
    assert m.step(inp(), 5.1).speed_cap == 15.0


def test_yield_timeout_requests_help():
    m = started()
    m.step(inp(trk()), 1.0)
    assert m.step(inp(trk()), 20.9).state == "YIELD"
    assert m.step(inp(trk()), 21.0).state == "REQUEST_HELP"


@pytest.mark.parametrize("label", ["barrier", "parcel"])
def test_blocked_clear_and_timeout(label):
    m = started()
    assert m.step(inp(trk(label)), 1.0).state == "BLOCKED"
    assert m.step(inp(), 2.49).state == "BLOCKED"
    assert m.step(inp(), 2.5).state == "FOLLOW_ROUTE"

    m = started()
    m.step(inp(trk(label)), 1.0)
    assert m.step(inp(trk(label)), 20.99).state == "BLOCKED"
    out = m.step(inp(trk(label)), 21.0)
    assert out.state == "REQUEST_HELP" and "blocked_timeout" in m.reason


# ================================================================== JUNCTION / CornerWatch
def test_junction_cornerwatch_mode_a_and_rearm():
    m = started()
    mi = inp(JUNCTION)
    out = m.step(mi, 1.0)
    assert out.state == "JUNCTION" and out.speed_cap == 0
    _, outs, t = run(m, mi, 1.1, 1.0 + 3 * PAN_SETTLE_S + 2 * CFG.scan_dwell_s)
    pans = [o.pan for o in outs]
    assert -45.0 in pans and 45.0 in pans and pans.index(-45.0) < pans.index(45.0)
    assert outs[-1].state == "JUNCTION" and m._pending is not None
    req = m._pending[0]
    assert req.event_type == "junction" and set(req.scan) == {"left", "right"} and req.mode == "A"
    out = m.step(mi, t + 0.1)                 # rules answer on the next poll
    assert out.state == "FOLLOW_ROUTE" and out.speed_cap == 15.0
    assert out.last_decision["action"] == "FOLLOW_ROUTE"
    # marker still in view: ignored for junction_rearm_s
    out, outs, t2 = run(m, mi, t + 0.2, t + 0.1 + CFG.junction_rearm_s - 0.1)
    assert all(o.state == "FOLLOW_ROUTE" for o in outs)
    assert m.step(mi, t + 0.1 + CFG.junction_rearm_s).state == "JUNCTION"


def test_junction_hazard_recheck_then_help():
    m = started()
    mi = inp(JUNCTION, trk("pedestrian", 2, (0.0, 0.3, 0.1, 0.6), in_route=False))  # seen on every scan
    t = to_junction_decision(m, 1.0, mi)
    states = []
    for i in range(1, 200):
        out = m.step(mi, round(t + i * 0.1, 6))
        states.append(out.state)
        if out.state == "REQUEST_HELP":
            break
    assert states[-1] == "REQUEST_HELP" and "too_many_rechecks" in m.reason
    assert "FOLLOW_ROUTE" not in states
    assert m.last_decision["action"] == "WAIT_AND_RECHECK"
    assert MAX_RECHECKS == 3


def test_cornerwatch_vetoes_moving_action_with_side_hazard():
    c = FakeClient("B")
    m = started("B", c)
    side_ped = trk("pedestrian", 2, (0.0, 0.3, 0.1, 0.6), in_route=False)
    t = to_junction_decision(m, 1.0, inp(JUNCTION, side_ped))
    assert m.state.value == "WAIT_FOR_AI"
    c.reply("FOLLOW_ROUTE", t_recv=t + 0.5)
    out = m.step(inp(JUNCTION), t + 0.5)
    assert out.state == "JUNCTION" and out.speed_cap == 0
    assert out.last_decision["action"] == "FOLLOW_ROUTE"
    assert out.last_decision["action_taken"] == "WAIT_AND_RECHECK"


def test_scan_left_does_extra_scan_then_asks_again():
    c = FakeClient("B")
    m = started("B", c)
    t = to_junction_decision(m)
    c.reply("SCAN_LEFT", t_recv=t + 0.2)
    _, outs, t2 = run(m, inp(JUNCTION), t + 0.2, t + 0.2 + 2 * PAN_SETTLE_S + CFG.scan_dwell_s)
    assert -45.0 in [o.pan for o in outs] and 45.0 not in [o.pan for o in outs]
    assert len(c.requests) == 2 and outs[-1].state == "WAIT_FOR_AI"
    c.reply("FOLLOW_ROUTE", t_recv=t2 + 0.1)
    assert m.step(inp(JUNCTION), t2 + 0.1).state == "FOLLOW_ROUTE"


# ================================================================== WAIT_FOR_AI + validator
def test_wait_for_ai_timeout():
    c = FakeClient("C")
    m = started("C", c)
    t = to_junction_decision(m)
    sent = c.requests[-1][1]
    assert m.step(inp(JUNCTION), sent + 3.0).state == "WAIT_FOR_AI"
    out = m.step(inp(JUNCTION), sent + 3.01)
    assert out.state == "REQUEST_HELP" and m.reason == "decision_timeout"
    assert c.cancelled >= 1


@pytest.mark.parametrize("make,reason", [
    (lambda c, s: c.reply("FOLLOW_ROUTE", t_recv=s + 3.2), "late"),
    (lambda c, s: c.reply("FOLLOW_ROUTE", mission_epoch=0), "wrong_epoch"),
    (lambda c, s: c.reply("FOLLOW_ROUTE", request_id="other"), "wrong_request_id"),
    (lambda c, s: c.reply("SPEED_UP"), "disallowed_action"),
    (lambda c, s: c.queue.append(({"error": "http_503"}, s + 0.2)), "error:http_503"),   # transport error keeps its reason
    (lambda c, s: c.reply("FOLLOW_ROUTE", confidence=1.5), "malformed"),
])
def test_rejected_responses_request_help(make, reason):
    c = FakeClient("B")
    m = started("B", c)
    t = to_junction_decision(m)
    sent = c.requests[-1][1]
    make(c, sent)
    out = m.step(inp(JUNCTION), sent + 0.3)
    assert out.state == "REQUEST_HELP" and m.reason == f"rejected:{reason}" and out.speed_cap == 0


def test_duplicate_and_unsolicited_request_help():
    c = FakeClient("B")
    m = started("B", c)
    t = to_junction_decision(m)
    raw = c.reply("FOLLOW_ROUTE", t_recv=t + 0.2)
    assert m.step(inp(), t + 0.2).state == "FOLLOW_ROUTE"
    c.queue.append((raw, t + 0.4))
    assert m.step(inp(), t + 0.4).state == "REQUEST_HELP" and m.reason == "rejected:duplicate"

    c2 = FakeClient("B")
    m2 = started("B", c2)
    c2.queue.append(({"request_id": "x", "mission_epoch": 1, "action": "FOLLOW_ROUTE", "confidence": 1}, 1.0))
    assert m2.step(inp(), 1.0).state == "REQUEST_HELP" and m2.reason == "rejected:unsolicited"


def test_old_mission_reply_rejected_after_restart():
    c = FakeClient("B")
    m = started("B", c)
    t = to_junction_decision(m)
    old_req, old_sent = c.requests[-1]
    m.stop("operator", t)
    assert m.state.value == "IDLE"
    m.start("station_b", "B", t + 1)
    m.step(inp(self_check=OK), t + 1)
    t2 = to_junction_decision(m, t + 2)
    c.queue.append(({"request_id": c.requests[-1][0].request_id, "mission_epoch": old_req.mission_epoch,
                     "action": "FOLLOW_ROUTE", "confidence": 0.9}, t2 + 0.1))
    assert m.step(inp(JUNCTION), t2 + 0.1).state == "REQUEST_HELP" and m.reason == "rejected:wrong_epoch"


@pytest.mark.parametrize("action,tracks,state", [
    ("STOP", [], "REQUEST_HELP"),
    ("REQUEST_HELP", [], "REQUEST_HELP"),
    ("ARRIVED", [], "REQUEST_HELP"),
    ("ARRIVED", [STATION_B], "ARRIVED"),
    ("WAIT_AND_RECHECK", [], "JUNCTION"),
])
def test_decision_actions_map_to_states(action, tracks, state):
    c = FakeClient("B")
    m = started("B", c)
    t = to_junction_decision(m)
    c.reply(action, t_recv=t + 0.2)
    out = m.step(inp(JUNCTION, *tracks), t + 0.2)
    assert out.state == state and out.speed_cap == 0


# ================================================================== route loss / REACQUIRE / ARRIVED
def test_route_lost_reacquire_and_timeout():
    m = started()
    lost = inp(line=[0, 0, 0])
    out = m.step(lost, 1.0)
    assert out.state == "FOLLOW_ROUTE" and out.drive == "stop" and out.speed_cap == 0
    m.step(lost, 1.99)
    out = m.step(lost, 2.0)                   # route_lost event, mode A asked
    assert m._pending is not None and m._pending[0].event_type == "route_lost"
    out = m.step(lost, 2.1)
    assert out.drive == "creep_reacquire" and 0 < out.speed_cap < CFG.route_speed
    out = m.step(inp(line=[1, 0, 0]), 2.5)
    assert out.drive == "follow_line" and out.speed_cap == 15.0

    m = started()
    m.step(lost, 1.0)
    m.step(lost, 2.0)
    m.step(lost, 2.1)
    assert m.step(lost, 2.1 + REACQUIRE_MAX_S).drive == "creep_reacquire"
    assert m.step(lost, 2.2 + REACQUIRE_MAX_S).state == "REQUEST_HELP"


def test_route_lost_with_hazard_stops():
    m = started()
    lost = inp(trk(in_route=False), line=[0, 0, 0], ultrasonic_cm=15.0)
    m._ambiguous_rearm_until = 1e9           # isolate the route_lost path from the sonar trigger
    m.step(lost, 1.0)
    m.step(lost, 2.0)
    assert m.step(lost, 2.1).state == "REQUEST_HELP"


def test_ambiguous_sonar_event():
    m = started()
    near = inp(ultrasonic_cm=20.0)
    m.step(near, 1.0)
    assert m._pending[0].event_type == "ambiguous"
    states = [m.step(near, round(1.1 + i * 0.1, 6)).state for i in range(80)]
    assert "REQUEST_HELP" in states and m.reason.startswith("too_many_rechecks")


def test_arrival_confirm_time_and_height():
    m = started()
    out = m.step(inp(STATION_B), 1.0)
    assert out.state == "FOLLOW_ROUTE" and out.speed_cap == 0       # stopped while confirming
    assert m.step(inp(STATION_B), 1.99).state == "FOLLOW_ROUTE"
    out = m.step(inp(STATION_B), 2.0)
    assert out.state == "ARRIVED" and out.event == "arrival"

    m = started()
    small = trk("station_b", 7, (0.4, 0.4, 0.6, 0.6))              # height 0.20 < 0.25
    _, outs, _ = run(m, inp(small), 1.0, 5.0)
    assert all(o.state == "FOLLOW_ROUTE" and o.speed_cap == 15.0 for o in outs)

    m = started()
    m.step(inp(STATION_B), 1.0)
    m.step(inp(), 1.5)                                               # interrupted: restart the 1 s
    assert m.step(inp(STATION_B), 2.0).state == "FOLLOW_ROUTE"
    assert m.step(inp(STATION_B), 3.0).state == "ARRIVED"

    m = started()                                                    # station_a is not the target
    assert m.step(inp(replace(STATION_B, label="station_a")), 3.0).speed_cap == 15.0


# ================================================================== mode changes / motion invariant
def test_set_mode_only_while_stopped():
    m = started()
    assert m.step(inp(), 1.0).speed_cap > 0
    with pytest.raises(RuntimeError):
        m.set_mode("B", FakeClient("B"))
    with pytest.raises(RuntimeError):
        m.start("station_b", "A", 1.1)
    m.step(inp(trk()), 1.2)                   # yielding: stopped
    with pytest.raises(ValueError):
        m.set_mode("C", FakeClient("B"))
    m.set_mode("B", FakeClient("B"))
    assert m.mode == "B"


def test_set_mode_refused_while_waiting_for_decision():
    c = FakeClient("B")
    m = started("B", c)
    to_junction_decision(m)
    with pytest.raises(RuntimeError):
        m.set_mode("A", LocalRulesClient())


def test_no_motion_outside_follow_route_synthetic_fuzz():
    rng = random.Random(0)
    labels = ["pedestrian", "barrier", "parcel", "station_a", "station_b", "junction"]
    for mode in ("A", "B"):
        c = LocalRulesClient() if mode == "A" else FakeClient("B")
        m = Mission(CFG, c)
        m.start("station_b", mode, 0)
        t = 0.0
        for i in range(3000):
            t = round(t + 0.05, 6)
            tracks = [trk(rng.choice(labels), j, (0.4, 0.3, 0.6, 0.3 + rng.random() * 0.4), rng.random() < 0.5)
                      for j in range(rng.choice([0, 0, 0, 1, 2]))]
            mi = MissionInput(tracks, rng.choice([None, 10.0, 50.0, 200.0]), rng.random() > 0.02, [1, 2, 3],
                              rng.choice([[0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0]]), rng.random() > 0.01,
                              OK)
            if mode == "B" and c.requests and rng.random() < 0.3 and not c.queue:
                c.reply(rng.choice(list(Action)).value, t_recv=t)
            out = m.step(mi, t)
            if out.speed_cap > 0:
                assert out.state == "FOLLOW_ROUTE" and out.drive in ("follow_line", "creep_reacquire")
                assert out.speed_cap <= CFG.route_speed
            else:
                assert out.drive == "stop" or out.state == "FOLLOW_ROUTE"
            if out.state in ("ARRIVED", "FAULT", "REQUEST_HELP"):
                assert out.speed_cap == 0
                m.stop("fuzz", t)
                m.start("station_b", mode, t)


def test_line_state():
    assert [line_state(x) for x in ([0, 1, 0], [1, 1, 1], [1, 1, 0], [0, 0, 1], [0, 0, 0], None)] == \
        ["on_line", "on_line", "left", "right", "lost", "unknown"]


# ================================================================== StopLine Inspector
def test_inspector_round_trip(tmp_path):
    ins = Inspector(tmp_path, "sess-synthetic", jpeg_source=lambda: b"\xff\xd8synthetic\xff\xd9")
    rec = EventRecord("", 1.0, 2.0, "yield", "FOLLOW_ROUTE", "YIELD", "A", "v1",
                      tracks=[{"track_id": 1, "label": "pedestrian"}], ultrasonic_cm=None, scenario="toy_ped_cross")
    ins.log(rec)
    ins.log(EventRecord("", 3.0, 4.0, "state", "YIELD", "FOLLOW_ROUTE", "A", "v1"))
    ins.log_frame(1, 0.5, [RawDetection("pedestrian", 0.8, BOX)])
    events = load_events(tmp_path / "sess-synthetic" / "events.jsonl")
    assert [e.event_type for e in events] == ["yield", "state"]
    assert events[0].session_id == "sess-synthetic" and events[0].scenario == "toy_ped_cross"
    assert events[0].image_path == "images/00001.jpg"
    assert (tmp_path / "sess-synthetic" / events[0].image_path).read_bytes().startswith(b"\xff\xd8")
    frame = json.loads((tmp_path / "sess-synthetic" / "frames.jsonl").read_text().splitlines()[0])
    assert frame == {"session_id": "sess-synthetic", "frame": 1, "t_mono": 0.5,
                     "detections": [{"label": "pedestrian", "score": 0.8, "box": list(BOX)}]}


def test_inspector_never_raises(tmp_path):
    def broken():
        raise OSError("camera gone")
    ins = Inspector(tmp_path, "s", jpeg_source=broken)
    assert ins.log(EventRecord("", 0, 0, "state", "IDLE", "SELF_CHECK", "A", "v")).image_path is None
    blocker = tmp_path / "file"
    blocker.write_text("x")
    bad = Inspector(blocker, "s")             # session dir cannot be created under a file
    assert bad.log(EventRecord("", 0, 0, "state", "IDLE", "SELF_CHECK", "A", "v")) is None
    bad.log_frame(1, 0.0, [])


def test_mission_logs_decision_packets(tmp_path):
    ins = Inspector(tmp_path, "mission-synthetic")
    c = FakeClient("B")
    m = started("B", c, ins)
    t = to_junction_decision(m)
    c.reply("FOLLOW_ROUTE", t_recv=t + 0.4)
    m.step(inp(JUNCTION), t + 0.4)
    events = load_events(tmp_path / "mission-synthetic" / "events.jsonl")
    decisions = [e for e in events if e.request is not None]
    assert len(decisions) == 1
    d = decisions[0]
    assert d.event_type == "junction" and d.action_taken == "FOLLOW_ROUTE" and d.mode == "B"
    assert d.latency_s == pytest.approx(0.4) and d.response["model_version"] == "fake"
    assert DecisionRequest.from_dict(d.request).request_id == c.requests[-1][0].request_id
    assert [e.state_to for e in events if e.event_type == "state"][:2] == ["SELF_CHECK", "FOLLOW_ROUTE"]
