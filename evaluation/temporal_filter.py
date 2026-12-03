"""Q2: how many false and missed events does multi-frame confirmation remove? (sections 9 and 11)

Replays logged detector frames (frames.jsonl) through the real on-car Tracker and through a
single-frame baseline, and scores both against human-labeled ground_truth.json (contract formats).
The baseline acts on every above-threshold detection at once: it is the same Tracker with k=1 of
n=1 and drop after 1 miss, so an event starts on the first detection and ends on the first gap;
using the same code keeps the comparison about confirmation only, not about matching.

Scoring (contract "frame logs" section): an event is one confirmed track, from its confirmation to
its last frame. A labeled event is detected when a confirmed track of the same label overlaps it;
delay = confirmation time - labeled start (floored at 0). A confirmed track that overlaps no labeled
event of its label is a false event.

Grid search (section 9): k 2-4, n 4-7 (k <= n), drop 4/8/12, objective lexicographic: no missed
pedestrian or barrier events, then fewest false events per minute, then shortest mean delay.
Selection uses only recordings outside the frozen event test split; test recordings are scored
afterwards with the chosen and default settings and never influence the choice.

    python -m evaluation.temporal_filter --sessions data/routeguard --thresholds models/routeguard/thresholds.json
Writes results/temporal_filter.json and .md.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picar_os.routeguard.contract import CLASSES, DATA_DIR, MissionConfig, RawDetection, TrackerConfig  # noqa: E402
from picar_os.routeguard.tracker import Tracker, load_thresholds  # noqa: E402

from evaluation.metrics import percentile  # noqa: E402

CRITICAL = ("pedestrian", "barrier")     # objective step 1: none of these may be missed
GRID_K = (2, 3, 4)
GRID_N = (4, 5, 6, 7)
GRID_DROP = (4, 8, 12)


@dataclass
class Recording:
    session_id: str
    frames: list[tuple[float, list[RawDetection]]]   # (t_mono, detections), time-ordered
    truth: list[dict]                                 # {"label", "t_start", "t_end", "in_route"}

    @property
    def duration_s(self) -> float:
        return self.frames[-1][0] - self.frames[0][0] if len(self.frames) > 1 else 0.0

    @property
    def fps(self) -> float | None:
        dts = [b[0] - a[0] for a, b in zip(self.frames, self.frames[1:]) if b[0] > a[0]]
        med = percentile(dts, 50)
        return 1.0 / med if med else None


def load_recording(session_dir: str | Path) -> Recording:
    d = Path(session_dir)
    frames = []
    for line in (d / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            t = float(r["t_mono"])
        except (ValueError, KeyError, TypeError):
            continue                      # a line torn by a power cut on the car: skip, don't abort
        if not math.isfinite(t):
            continue
        dets = [RawDetection(x["label"], float(x["score"]), tuple(float(v) for v in x["box"]))  # type: ignore[arg-type]
                for x in r.get("detections", [])]
        frames.append((t, dets))
    frames.sort(key=lambda f: f[0])
    gt = json.loads((d / "ground_truth.json").read_text(encoding="utf-8"))
    truth = [{"label": e["label"], "t_start": float(e["t_start"]), "t_end": float(e["t_end"]),
              "in_route": bool(e.get("in_route", True))} for e in gt.get("events", [])]
    return Recording(str(gt.get("session_id") or d.name), frames, truth)


def find_recordings(paths: list[str | Path]) -> list[Recording]:
    """Each path is a session dir (frames.jsonl + ground_truth.json) or a dir of session dirs."""
    out = []
    for p in map(Path, paths):
        dirs = [p] if (p / "frames.jsonl").exists() else sorted(x for x in p.iterdir() if x.is_dir())
        out += [load_recording(x) for x in dirs if (x / "frames.jsonl").exists() and (x / "ground_truth.json").exists()]
    return out


# ---------------------------------------------------------------- events
def baseline_config(cfg: TrackerConfig) -> TrackerConfig:
    return replace(cfg, confirm_k=1, confirm_n=1, drop_after=1, thresholds=dict(cfg.thresholds))


def detected_events(rec: Recording, cfg: TrackerConfig,
                    route_region: tuple[float, float] = MissionConfig().route_region) -> list[dict]:
    """Confirmed-track intervals produced by the real Tracker on one recording."""
    tr = Tracker(cfg, route_region)
    events: dict[int, dict] = {}
    for t, dets in rec.frames:
        for s in tr.update(dets, t):
            e = events.get(s.track_id)
            if e is None:
                events[s.track_id] = {"track_id": s.track_id, "label": s.label, "t_first": t - s.age_s,
                                      "t_confirm": t, "t_end": t, "in_route": s.in_route}
            else:
                e["t_end"] = t
                e["in_route"] = e["in_route"] or s.in_route
    return sorted(events.values(), key=lambda e: e["t_confirm"])


def _overlaps(e: dict, g: dict) -> bool:
    return e["label"] == g["label"] and e["t_confirm"] <= g["t_end"] and e["t_end"] >= g["t_start"]


def score(recs: list[Recording], cfg: TrackerConfig,
          route_region: tuple[float, float] = MissionConfig().route_region) -> dict:
    """False events per minute, missed events (critical = pedestrian/barrier) and delay, overall
    and per class, for one tracker configuration over all recordings."""
    seconds, false, delays = 0.0, 0, []
    per = {c: {"n_truth": 0, "missed": 0, "false": 0, "delays": []} for c in CLASSES}
    for rec in recs:
        seconds += rec.duration_s
        evs = detected_events(rec, cfg, route_region)
        for g in rec.truth:
            pc = per.setdefault(g["label"], {"n_truth": 0, "missed": 0, "false": 0, "delays": []})
            pc["n_truth"] += 1
            hits = [e for e in evs if _overlaps(e, g)]
            if not hits:
                pc["missed"] += 1
                continue
            d = max(0.0, min(e["t_confirm"] for e in hits) - g["t_start"])
            pc["delays"].append(d)
            delays.append(d)
        for e in evs:
            if not any(_overlaps(e, g) for g in rec.truth):
                false += 1
                per.setdefault(e["label"], {"n_truth": 0, "missed": 0, "false": 0, "delays": []})["false"] += 1
    minutes = seconds / 60.0
    return {
        "minutes": minutes,
        "n_truth": sum(p["n_truth"] for p in per.values()),
        "missed": sum(p["missed"] for p in per.values()),
        "missed_critical": sum(per[c]["missed"] for c in CRITICAL),
        "false_events": false,
        "false_per_min": false / minutes if minutes > 0 else None,
        "delay_mean_s": sum(delays) / len(delays) if delays else None,
        "delay_p50_s": percentile(delays, 50),
        "delay_p95_s": percentile(delays, 95),
        "per_class": {c: {"n_truth": p["n_truth"], "missed": p["missed"], "false": p["false"],
                          "delay_mean_s": sum(p["delays"]) / len(p["delays"]) if p["delays"] else None}
                      for c, p in per.items()},
    }


def objective(s: dict) -> tuple[int, float, float]:
    """Section 9 lexicographic objective (smaller is better)."""
    fpm = s["false_per_min"] if s["false_per_min"] is not None else math.inf
    delay = s["delay_mean_s"] if s["delay_mean_s"] is not None else math.inf
    return s["missed_critical"], fpm, delay


def grid(ks=GRID_K, ns=GRID_N, drops=GRID_DROP) -> list[tuple[int, int, int]]:
    return [(k, n, d) for k, n, d in itertools.product(ks, ns, drops) if k <= n]


def grid_search(recs: list[Recording], base: TrackerConfig, configs: list[tuple[int, int, int]] | None = None,
                route_region: tuple[float, float] = MissionConfig().route_region) -> list[dict]:
    """Every (k, n, drop) scored and sorted best-first by the lexicographic objective."""
    rows = []
    for k, n, d in configs or grid():
        cfg = replace(base, confirm_k=k, confirm_n=n, drop_after=d, thresholds=dict(base.thresholds))
        rows.append({"k": k, "n": n, "drop": d, "score": score(recs, cfg, route_region)})
    rows.sort(key=lambda r: (objective(r["score"]), r["n"], r["k"], r["drop"]))
    return rows


# ---------------------------------------------------------------- run + report
def evaluate(recs: list[Recording], base: TrackerConfig, test_sessions: set[str] | None = None,
             route_region: tuple[float, float] = MissionConfig().route_region) -> dict:
    test_sessions = test_sessions or set()
    tune = [r for r in recs if r.session_id not in test_sessions]
    test = [r for r in recs if r.session_id in test_sessions]
    fps = [f for f in (r.fps for r in recs) if f]
    out: dict = {"tune_sessions": [r.session_id for r in tune], "test_sessions": [r.session_id for r in test],
                 "measured_fps_median": percentile(fps, 50), "thresholds": dict(base.thresholds),
                 "default": {"k": base.confirm_k, "n": base.confirm_n, "drop": base.drop_after}}
    if not tune:
        out["error"] = "no recordings outside the test split; nothing to tune on"
        return out
    rows = grid_search(tune, base, route_region=route_region)
    best = rows[0]
    out["tune"] = {"baseline": score(tune, baseline_config(base), route_region),
                   "default": score(tune, base, route_region), "best": best, "grid": rows}
    if test:
        chosen = replace(base, confirm_k=best["k"], confirm_n=best["n"], drop_after=best["drop"],
                         thresholds=dict(base.thresholds))
        out["test"] = {"baseline": score(test, baseline_config(base), route_region),
                       "default": score(test, base, route_region), "chosen": score(test, chosen, route_region)}
    return out


def _f(v, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _row(name: str, s: dict) -> str:
    return (f"| {name} | {s['missed_critical']} | {s['missed']}/{s['n_truth']} | {s['false_events']} | "
            f"{_f(s['false_per_min'])} | {_f(s['delay_mean_s'], 3)} | {_f(s['delay_p95_s'], 3)} | {_f(s['minutes'], 1)} |")


HEAD = ["| Setting | missed ped/barrier | missed (all) | false events | false/min | delay mean s | delay p95 s | minutes |",
        "|---|---|---|---|---|---|---|---|"]


def markdown(res: dict) -> str:
    lines = ["# Q2: temporal filter vs single-frame decisions", ""]
    if "error" in res:
        return "\n".join(lines + [f"Not evaluated: {res['error']}.", ""])
    fps = res["measured_fps_median"]
    t = res["tune"]
    b = t["best"]
    d = res["default"]
    lines += [f"Recordings used for selection: {len(res['tune_sessions'])}; held-out test recordings: "
              f"{len(res['test_sessions'])}. Measured detector rate (median): {_f(fps, 1)} fps.", "",
              "## Selection recordings", ""] + HEAD + [
        _row("single frame (k=1/1, drop 1)", t["baseline"]),
        _row(f"default (k={d['k']}/{d['n']}, drop {d['drop']})", t["default"]),
        _row(f"best (k={b['k']}/{b['n']}, drop {b['drop']})", b["score"]), ""]
    if fps:
        lines += [f"Best windows at {fps:.1f} fps: confirm {1000 * b['n'] / fps:.0f} ms, drop {1000 * b['drop'] / fps:.0f} ms.", ""]
    if "test" in res:
        lines += ["## Held-out test recordings (not used for selection)", ""] + HEAD + [
            _row("single frame", res["test"]["baseline"]), _row("default", res["test"]["default"]),
            _row("chosen", res["test"]["chosen"]), ""]
    lines += ["## Grid (best first; objective: missed ped/barrier, then false/min, then mean delay)", "",
              "| k | n | drop | missed ped/barrier | false/min | delay mean s |", "|---|---|---|---|---|---|"]
    for r in t["grid"]:
        s = r["score"]
        lines.append(f"| {r['k']} | {r['n']} | {r['drop']} | {s['missed_critical']} | {_f(s['false_per_min'])} | "
                     f"{_f(s['delay_mean_s'], 3)} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    from evaluation.replay import load_test_sessions
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", default=[str(ROOT / DATA_DIR)],
                    help="session dirs, or dirs of session dirs, with frames.jsonl + ground_truth.json")
    ap.add_argument("--thresholds", help="thresholds.json used on the car (default 0.5 per class)")
    ap.add_argument("--split", default=str(ROOT / DATA_DIR / "event_split.json"),
                    help="frozen event split; its test sessions are never used for selection")
    ap.add_argument("--out", default=str(ROOT / "results" / "temporal_filter.json"))
    a = ap.parse_args(argv)
    recs = find_recordings(a.sessions)
    if not recs:
        print("error: no session with both frames.jsonl and ground_truth.json found", file=sys.stderr)
        return 2
    base = TrackerConfig()
    if a.thresholds:
        _, base.thresholds = load_thresholds(a.thresholds)
    res = evaluate(recs, base, load_test_sessions(a.split))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = markdown(res)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0 if "error" not in res else 2


if __name__ == "__main__":
    sys.exit(main())
