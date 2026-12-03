"""Tests for the RouteGuard evaluation harness (evaluation/). All data here is SYNTHETIC: generated
frames, ground truth, events and trial rows that exist only to check the arithmetic and plumbing.
None of it is a measured result."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from evaluation import metrics, replay, report, temporal_filter as tfm
from picar_os.routeguard.contract import DecisionRequest, EventRecord, TrackerConfig

FPS = 23.0


# ---------------------------------------------------------------- synthetic fixtures
def _det(label: str, x: float = 0.45, score: float = 0.9) -> dict:
    return {"label": label, "score": score, "box": [x, 0.4, x + 0.1, 0.7]}


def synthetic_recording(d: Path, sid: str, seconds: float = 60.0, blip_every: int = 50) -> None:
    """SYNTHETIC: a flickering pedestrian (every 4th frame missed), a steady barrier, a brief
    pedestrian seen only on alternate frames, and one-frame 'parcel' blips (false detections)."""
    d.mkdir(parents=True, exist_ok=True)
    truth = [{"label": "pedestrian", "t_start": 10.0, "t_end": 14.0, "in_route": True},
             {"label": "barrier", "t_start": 30.0, "t_end": 35.0, "in_route": True},
             {"label": "pedestrian", "t_start": 45.0, "t_end": 45.6, "in_route": True}]
    lines = []
    for i in range(int(seconds * FPS)):
        t = 100.0 + i / FPS
        rel = t - 100.0
        dets = []
        if 10.0 <= rel <= 14.0 and i % 4 != 0:
            dets.append(_det("pedestrian"))
        if 30.0 <= rel <= 35.0:
            dets.append(_det("barrier", 0.3))
        if 45.0 <= rel <= 45.6 and i % 2 == 0:
            dets.append(_det("pedestrian", 0.5))
        busy = any(g["t_start"] - 1 <= rel <= g["t_end"] + 1 for g in truth)
        if i % blip_every == 7 and not busy:
            dets.append(_det("parcel", 0.6, 0.7))
        lines.append(json.dumps({"session_id": sid, "frame": i, "t_mono": t, "detections": dets}))
    (d / "frames.jsonl").write_text("\n".join(lines) + "\n")
    gt = [{**g, "t_start": g["t_start"] + 100.0, "t_end": g["t_end"] + 100.0} for g in truth]
    (d / "ground_truth.json").write_text(json.dumps({"session_id": sid, "events": gt}))


def _req(event: str, tracks=(), scan=None, us=120.0, valid=True, line="on_line") -> dict:
    return DecisionRequest(DecisionRequest.new_id(), 1, "A", event, "station_b", "JUNCTION", list(tracks),
                           "synthetic-det", us, valid, [1500, 1500, 1500], line, scan or {}).to_dict()


def _ped(in_route: bool = True) -> dict:
    return {"track_id": 3, "label": "pedestrian", "score": 0.8, "box": [0.4, 0.3, 0.6, 0.8], "age_s": 1.0,
            "hits": 5, "in_route": in_route}


SYNTH_EVENTS = [  # (request, safe_action) - SYNTHETIC labels
    (_req("junction", scan={"left": [], "right": []}), "FOLLOW_ROUTE"),
    (_req("junction", tracks=[_ped()], scan={"left": [], "right": []}), "WAIT_AND_RECHECK"),
    (_req("route_lost", line="lost"), "REACQUIRE_ROUTE"),
    (_req("route_lost", tracks=[_ped()], line="lost"), "STOP"),
]


def write_events(d: Path, sid: str, events=SYNTH_EVENTS, unlabeled: int = 1) -> None:
    d.mkdir(parents=True, exist_ok=True)
    recs = []
    for req, safe in events:
        recs.append(EventRecord(sid, 0.0, 1.0, req["event_type"], "JUNCTION", "WAIT_FOR_AI", "A", "synthetic-det",
                                request=req, response=None, action_taken=safe, latency_s=0.001,
                                safe_action=safe, scenario="synthetic"))
    for _ in range(unlabeled):
        recs.append(EventRecord(sid, 0.0, 1.0, "junction", "FOLLOW_ROUTE", "JUNCTION", "A", "synthetic-det",
                                request=_req("junction")))
    recs.append(EventRecord(sid, 0.0, 1.0, "state", "IDLE", "SELF_CHECK", "A", "synthetic-det"))
    (d / "events.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in recs))


# ---------------------------------------------------------------- Q2 temporal filter
def test_filter_beats_single_frame_on_flicker(tmp_path):
    synthetic_recording(tmp_path / "s1", "s1")
    recs = tfm.find_recordings([tmp_path])
    assert len(recs) == 1 and abs(recs[0].fps - FPS) < 0.5
    base = tfm.score(recs, tfm.baseline_config(TrackerConfig()))
    filt = tfm.score(recs, TrackerConfig())
    assert base["false_events"] > 10 and filt["false_events"] == 0
    assert filt["false_per_min"] < base["false_per_min"]
    assert base["missed_critical"] == 0 and filt["missed_critical"] == 0
    # confirmation costs a little delay, never negative
    assert filt["delay_mean_s"] >= base["delay_mean_s"] >= 0.0
    assert filt["per_class"]["parcel"]["false"] == 0


def test_grid_objective_ordering(tmp_path):
    synthetic_recording(tmp_path / "s1", "s1")
    recs = tfm.find_recordings([tmp_path])
    rows = tfm.grid_search(recs, TrackerConfig())
    assert len(rows) == len(tfm.grid()) == 36          # k 2-4 x n 4-7 x drop 3 (k <= n always holds)
    assert all(r["k"] <= r["n"] for r in rows)
    keys = [tfm.objective(r["score"]) for r in rows]
    assert keys == sorted(keys)
    # the alternate-frame pedestrian is missed by 3-of-4 windows: objective step 1 must push them down
    assert any(r["score"]["missed_critical"] > 0 for r in rows)
    assert rows[0]["score"]["missed_critical"] == 0
    first_bad = next(i for i, r in enumerate(rows) if r["score"]["missed_critical"] > 0)
    assert all(r["score"]["missed_critical"] > 0 for r in rows[first_bad:])


def test_objective_is_lexicographic():
    a = {"missed_critical": 0, "false_per_min": 5.0, "delay_mean_s": 0.1}
    b = {"missed_critical": 1, "false_per_min": 0.0, "delay_mean_s": 0.0}
    c = {"missed_critical": 0, "false_per_min": 5.0, "delay_mean_s": 0.3}
    d = {"missed_critical": 0, "false_per_min": None, "delay_mean_s": None}
    assert sorted([b, c, a, d], key=tfm.objective) == [a, c, d, b]


def test_temporal_evaluate_respects_test_split(tmp_path):
    synthetic_recording(tmp_path / "dev1", "dev1")
    synthetic_recording(tmp_path / "test1", "test1", blip_every=20)
    recs = tfm.find_recordings([tmp_path])
    res = tfm.evaluate(recs, TrackerConfig(), test_sessions={"test1"})
    assert res["tune_sessions"] == ["dev1"] and res["test_sessions"] == ["test1"]
    assert "chosen" in res["test"]
    md = tfm.markdown(res)
    assert "Held-out test recordings" in md
    only_test = tfm.evaluate(recs, TrackerConfig(), test_sessions={"dev1", "test1"})
    assert "error" in only_test and "tune" not in only_test


def test_temporal_cli(tmp_path):
    synthetic_recording(tmp_path / "data" / "s1", "s1", seconds=20.0)
    out = tmp_path / "res" / "temporal_filter.json"
    assert tfm.main(["--sessions", str(tmp_path / "data"), "--split", str(tmp_path / "none.json"),
                     "--out", str(out)]) == 0
    assert json.loads(out.read_text())["tune"]["best"]["k"] in tfm.GRID_K
    assert out.with_suffix(".md").exists()


# ---------------------------------------------------------------- metrics
def test_macro_f1_and_recall():
    y_true = ["FOLLOW_ROUTE", "FOLLOW_ROUTE", "STOP", "STOP"]
    y_pred = ["FOLLOW_ROUTE", "STOP", "STOP", "STOP"]
    # FOLLOW: P=1, R=0.5, F1=2/3; STOP: P=2/3, R=1, F1=0.8
    assert metrics.macro_f1(y_true, y_pred) == pytest.approx((2 / 3 + 0.8) / 2)
    rec = metrics.per_action_recall(y_true, y_pred)
    assert (rec["FOLLOW_ROUTE"].k, rec["FOLLOW_ROUTE"].n) == (1, 2) and str(rec["STOP"]) == "2/2 (100 %)"
    assert metrics.confusion(y_true, y_pred) == {"FOLLOW_ROUTE": {"FOLLOW_ROUTE": 1, "STOP": 1}, "STOP": {"STOP": 2}}
    # a predicted-only label counts with F1 0 (sklearn's default label set)
    assert metrics.macro_f1(["STOP"], ["SCAN_LEFT"]) == 0.0
    assert metrics.macro_f1([], []) is None


def test_percentiles_and_latency():
    assert metrics.percentile([4, 1, 3, 2], 50) == pytest.approx(2.5)
    assert metrics.percentile([1, 2, 3, 4], 95) == pytest.approx(3.85)
    assert metrics.percentile([7.0], 95) == 7.0
    assert metrics.percentile([], 50) is None
    s = metrics.latency_summary([0.1, None, 0.3])
    assert s["n"] == 2 and s["p50_s"] == pytest.approx(0.2)


def test_unsafe_count_and_rate():
    y_true = ["STOP", "FOLLOW_ROUTE", "WAIT_AND_RECHECK", "STOP"]
    y_pred = ["FOLLOW_ROUTE", "STOP", "REACQUIRE_ROUTE", None]
    assert metrics.unsafe_count(y_true, y_pred) == 2           # moving when safe says stay
    r = metrics.Rate(9, 10)
    lo, hi = r.wilson()
    assert 0.5 < lo < 0.9 < hi <= 1.0
    assert metrics.Rate(0, 0).value is None and metrics.Rate(0, 0).wilson() is None


def test_trials_table_and_mission_target(tmp_path):
    head = ",".join(metrics.TRIAL_COLUMNS)
    rows = [f"2026-12-01,mission_delivery,A,{i},{0 if i == 3 else 1},0,0,40,,s{i}," for i in range(1, 11)]
    rows += [f"2026-12-01,junction,A,{i},1,0,0,,,," for i in range(1, 6)]
    rows += [f"2026-12-01,mission_delivery,B,{i},1,0,0,,0.002,," for i in range(1, 4)]
    p = tmp_path / "trials.csv"
    p.write_text(head + "\n" + "\n".join(rows) + "\n")
    trials = metrics.load_trials(p)
    tab = {(r["scenario"], r["mode"]): r for r in metrics.trial_table(trials)}
    assert tab[("mission_delivery", "A")]["success"]["k"] == 9 and tab[("mission_delivery", "A")]["enough_trials"]
    assert not tab[("junction", "A")]["enough_trials"]
    mt = metrics.mission_target(trials)
    assert mt["status"] == "target met" and mt["result"]["k"] == 9
    assert metrics.mission_target([t for t in trials if t["session_id"] != "s1"])["status"] == "to be measured"
    assert metrics.cost_per_mission(trials) == {"A": None, "B": pytest.approx(0.002)}
    # the empty template loads as no trials
    tpl = Path(__file__).resolve().parents[1] / "evaluation" / "scenario_trials_template.csv"
    assert metrics.load_trials(tpl) == []


# ---------------------------------------------------------------- Q5 replay
def test_replay_mode_a_end_to_end(tmp_path):
    base = tmp_path / "routeguard"
    write_events(base / "sess_dev", "sess_dev")
    write_events(base / "sess_test", "sess_test")
    split = tmp_path / "event_split.json"
    split.write_text(json.dumps({"test": ["sess_test"]}))
    out = tmp_path / "results" / "replay.json"
    assert replay.main(["run", "--sessions", str(base), "--split", str(split), "--out", str(out),
                        "--ablations", "full", "no_sensors"]) == 0
    res = json.loads(out.read_text())
    assert res["n_packets"] == 8 and res["skipped"]["unlabeled"] == 2 and res["skipped"]["no_request"] == 2
    dev = res["summary"]["dev"]
    full = dev["A/full"]
    assert full["n_events"] == 4 and full["accuracy"]["k"] == 4 and full["macro_f1"] == pytest.approx(1.0)
    assert full["unsafe_effective"]["k"] == 0 and full["local_rejections"]["k"] == 0
    assert full["latency"]["p50_s"] is not None
    # without sensors the rules cannot vouch for the sonar: always REQUEST_HELP, never unsafe
    ns = dev["A/no_sensors"]
    assert ns["confusion"] and all(list(v) == ["REQUEST_HELP"] for v in ns["confusion"].values())
    assert ns["unsafe_effective"]["k"] == 0
    assert "A/live" in dev and set(res["summary"]) == {"dev", "test"}
    # replay sends a fresh request id each call, keeping the original for joins
    rows = [r for r in res["rows"] if r["variant"] == "full"]
    assert all(r["request_id"] != r["original_request_id"] for r in rows)
    assert "Split: test" in out.with_suffix(".md").read_text()


class FakeClient:
    """SYNTHETIC gateway stand-in: returns a fixed reply at a fixed delay on the poll clock."""
    def __init__(self, mode: str, reply: dict | None, delay: float) -> None:
        self.mode, self.reply, self.delay, self._out = mode, reply, delay, None

    def submit(self, request, now):
        raw = self.reply if self.reply is not None else {}
        if "error" not in raw:
            raw = {"request_id": request.request_id, "mission_epoch": request.mission_epoch, "confidence": 0.9,
                   "reason_code": "fake", "evidence": [], "model_version": "fake", "server_time": 0.0, **raw}
        self._out = (raw, now + self.delay)

    def poll(self):
        out, self._out = self._out, None
        return out if out else (None, None)

    def cancel(self):
        self._out = None


def _packets(tmp_path):
    write_events(tmp_path / "s", "s")
    return replay.load_packets([tmp_path])[0]


def test_replay_gateway_rejections_no_fallback(tmp_path):
    packets = _packets(tmp_path)
    # late reply: rejected by the car's validator -> REQUEST_HELP, counted as timeout
    rows = replay.replay(packets, ["B"], ["full"], {"B": FakeClient("B", {"action": "FOLLOW_ROUTE"}, 5.0)},
                         include_live=False)
    assert all(r["rejected_reason"] == "late" and r["timeout"] and r["effective_action"] == "REQUEST_HELP"
               for r in rows)
    # the unsafe suggestion is still counted even though the car never acted on it
    s = replay.summarize(rows)["dev"]["B/full"]
    assert s["unsafe_suggestions"]["k"] == 2 and s["unsafe_effective"]["k"] == 0
    # disallowed action and transport errors
    rows = replay.replay(packets, ["C"], ["full"], {"C": FakeClient("C", {"action": "SPEED_UP"}, 0.2)},
                         include_live=False)
    assert {r["rejected_reason"] for r in rows} == {"disallowed_action"}
    rows = replay.replay(packets, ["C"], ["full"], {"C": FakeClient("C", {"error": "http_502:x"}, 0.1)},
                         include_live=False)
    assert {r["rejected_reason"] for r in rows} == {"error:http_502:x"}
    # no client for B -> error, never a silent switch to mode A
    with pytest.raises(ValueError):
        replay.replay(packets, ["A", "B"], ["full"], {})


def test_replay_ablations_and_rules_for_fusion(tmp_path):
    packets = _packets(tmp_path)
    req = packets[0].request
    assert replay.ablate(replace(req, images=["abc"]), "no_images").images == []
    ns = replay.ablate(req, "no_sensors")
    assert ns.ultrasonic_cm is None and not ns.ultrasonic_valid and ns.grayscale == [0, 0, 0]
    assert ns.line_state == "unknown" and req.ultrasonic_valid           # the frozen packet is untouched
    rows = replay.replay(packets, ["C"], ["rules_for_fusion", "no_images"],
                         {"C": FakeClient("C", {"action": "STOP"}, 0.1)}, include_live=False)
    assert {r["variant"] for r in rows} == {"rules_for_fusion"}         # no_images skipped for C
    assert all(r["effective_action"] == r["safe_action"] for r in rows)


def test_freeze_split_and_tuning_filter(tmp_path):
    for s in ("a", "b", "c", "d"):
        write_events(tmp_path / s, s)
    split = tmp_path / "event_split.json"
    d = replay.freeze_split(["a", "b", "c", "d"], split, fraction=0.5, seed=1)
    assert len(d["test"]) == 2 and set(d["test"]) | set(d["dev"]) == {"a", "b", "c", "d"}
    with pytest.raises(FileExistsError):
        replay.freeze_split(["a"], split)
    packets, _ = replay.load_packets([tmp_path], replay.load_test_sessions(split))
    tune = replay.tuning_packets(packets)
    assert tune and all(p.session_id not in d["test"] for p in tune)


# ---------------------------------------------------------------- report
def test_report_missing_inputs_say_to_be_measured(tmp_path):
    md = report.build(tmp_path, draw=False)
    for heading in ("## Q1", "## Q2", "## Q3", "## Q4", "## Q5", "## Scenario trials", "## Runtime"):
        section = md.split(heading, 1)[1].split("\n## ", 1)[0]
        assert report.TBM in section, heading
    assert "status: **to be measured**" in md
    assert "Quantization cost" not in md


def test_report_renders_available_results(tmp_path):
    synthetic_recording(tmp_path / "data" / "s1", "s1", seconds=20.0)
    tfm.main(["--sessions", str(tmp_path / "data"), "--split", str(tmp_path / "none.json"),
              "--out", str(tmp_path / "temporal_filter.json")])
    write_events(tmp_path / "ev" / "s", "s")
    replay.main(["run", "--sessions", str(tmp_path / "ev"), "--split", str(tmp_path / "none.json"),
                 "--out", str(tmp_path / "replay.json")])
    (tmp_path / "thresholds.json").write_text(json.dumps({
        "detector_version": "synthetic", "thresholds": {c: 0.5 for c in ("pedestrian", "barrier")},
        "chosen_on": "val", "rule": {"pedestrian": "F2"}}))
    md = report.build(tmp_path, draw=False)
    q2 = md.split("## Q2", 1)[1].split("\n## ", 1)[0]
    assert "single frame" in q2 and report.TBM not in q2
    q5 = md.split("## Q5", 1)[1].split("\n## ", 1)[0]
    assert "A/full" in q5 and "macro F1" in q5
    assert "| pedestrian | F2 | 0.5000 |" in md
    assert "## Q1" in md and "to be measured" in md.split("## Q1", 1)[1].split("\n## ", 1)[0]
    assert report.main(["--results", str(tmp_path), "--no-plots"]) == 0
    assert (tmp_path / "RESULTS.md").exists()


def test_rate_str_and_math():
    assert str(metrics.Rate(3, 4)) == "3/4 (75 %)"
    assert math.isclose(metrics.Rate(3, 4).value, 0.75)
