"""Build results/RESULTS.md from whatever result files exist (proposal section 11, Q1-Q5).

The report is regenerated, never hand-edited, so every number in it traces back to a result file
written by a measurement script. A missing input shows "to be measured"; nothing is filled in,
estimated or carried over from the proposal. Plots are drawn only if matplotlib is installed.

Inputs (all optional, default paths under results/):
  float_vs_int8.json      training/evaluate.py report          Q1 (+ Q4 pedestrian recall by source)
  thresholds.json         training/thresholds.py               Q3 (+ thresholds_report.json for P/R)
  temporal_filter.json    evaluation/temporal_filter.py        Q2
  replay.json             evaluation/replay.py run             Q5
  scenario_trials.csv     filled copy of evaluation/scenario_trials_template.csv   scenarios, mission target, cost
  runtime.json            optional {"metric name": value} measured on the car (inference rate, CPU, temperature)

    python -m evaluation.report [--results results] [--trials results/scenario_trials.csv]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picar_os.routeguard.contract import CLASSES  # noqa: E402

from evaluation.metrics import (MIN_TRIALS, SCENARIOS, cost_per_mission, load_trials, mission_target,  # noqa: E402
                                trial_table)

TBM = "to be measured"
RUNTIME_METRICS = ("IMX500 inference rate (fps)", "Pi CPU load (%)", "Pi temperature (C)",
                   "PiCar OS CPU detector rate (fps)", "detection-to-action latency (ms)")


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _f(v, nd: int = 3) -> str:
    return TBM if v is None else f"{v:.{nd}f}"


def _kn(d: dict | None) -> str:
    if not d or not d.get("n"):
        return TBM
    return f"{d['k']}/{d['n']} ({100 * d['k'] / d['n']:.0f} %)"


# ---------------------------------------------------------------- sections
def detector_section(fvi: dict | None) -> list[str]:
    out = ["## Q1 Detector: float vs INT8 (validation split)", ""]
    if not fvi or not fvi.get("models"):
        return out + [f"mAP@0.5 and mAP@0.5:0.95 for the float and the quantized model: {TBM}.", ""]
    models = fvi["models"]
    names = list(models)
    out += [f"Manifest: `{fvi.get('manifest', '?')}`; matcher IoU {fvi.get('iou_match', 0.5)} (training/evaluate.py).", "",
            "| Model | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|"]
    out += [f"| {n} | {_f(m.get('map50'))} | {_f(m.get('map50_95'))} |" for n, m in models.items()]
    if len(names) == 2:
        a, b = (models[n].get("map50_95") for n in names)
        out += ["", f"Quantization cost ({names[1]} - {names[0]}), mAP@0.5:0.95: "
                    f"{_f(None if a is None or b is None else b - a)}"]
    out += ["", "| Class | n_gt | " + " | ".join(f"{n} AP50 | {n} P | {n} R" for n in names) + " |",
            "|---|---|" + "---|---|---|" * len(names)]
    for c in CLASSES:
        cells = []
        for n in names:
            r = models[n].get("classes", {}).get(c, {})
            cells.append(f"{_f(r.get('ap50'))} | {_f(r.get('precision'))} | {_f(r.get('recall'))}")
        n_gt = models[names[0]].get("classes", {}).get(c, {}).get("n_gt", "?")
        out.append(f"| {c} | {n_gt} | " + " | ".join(cells) + " |")
    return out + [""]


def toy_vs_person_section(fvi: dict | None) -> list[str]:
    out = ["## Q4 Toy figures vs people (pedestrian recall at the pedestrian threshold)", ""]
    rows = []
    for n, m in (fvi or {}).get("models", {}).items():
        for src, v in sorted(m.get("pedestrian_recall_by_source", {}).items()):
            rows.append(f"| {n} | {src} | {_f(v.get('recall'))} | {v.get('n')} |")
    if not rows:
        return out + [f"Recall for toy figures and for people, each with its number of boxes: {TBM}.", ""]
    return out + ["| Model | Source | Recall | n boxes |", "|---|---|---|---|"] + rows + [""]


def thresholds_section(th: dict | None, rep: dict | None) -> list[str]:
    out = ["## Q3 Per-class thresholds (chosen on validation, never on test)", ""]
    if not th or not th.get("thresholds"):
        return out + [f"Thresholds from the precision/recall curves: {TBM}.", ""]
    out += [f"Detector `{th.get('detector_version', '?')}`, chosen on `{th.get('chosen_on', '?')}`.", "",
            "| Class | Rule | Threshold | Precision | Recall | Constraint met |", "|---|---|---|---|---|---|"]
    classes = (rep or {}).get("classes", {})
    for c in CLASSES:
        r = classes.get(c, {})
        met = r.get("constraint_met")
        out.append(f"| {c} | {th.get('rule', {}).get(c, r.get('rule', '?'))} | {_f(th['thresholds'].get(c), 4)} | "
                   f"{_f(r.get('precision'))} | {_f(r.get('recall'))} | "
                   f"{TBM if met is None else ('yes' if met else 'no: ' + str(r.get('note', '')))} |")
    return out + [""]


def temporal_section(tf: dict | None) -> list[str]:
    out = ["## Q2 Decisions over time: track filter vs single frames", ""]
    if not tf or "tune" not in tf:
        reason = (tf or {}).get("error")
        return out + [f"False events per minute, missed events and delay with and without the filter: {TBM}"
                      + (f" ({reason})" if reason else "") + ".", ""]
    from evaluation.temporal_filter import HEAD, _row
    t, d, b = tf["tune"], tf["default"], tf["tune"]["best"]
    out += [f"{len(tf['tune_sessions'])} selection recordings, {len(tf['test_sessions'])} held-out; "
            f"median detector rate {_f(tf.get('measured_fps_median'), 1)} fps.", ""] + HEAD + [
        _row("single frame", t["baseline"]), _row(f"default {d['k']}/{d['n']}, drop {d['drop']}", t["default"]),
        _row(f"best {b['k']}/{b['n']}, drop {b['drop']}", b["score"])]
    if "test" in tf:
        out += ["", "Held-out test recordings:", ""] + HEAD + [
            _row("single frame", tf["test"]["baseline"]), _row("default", tf["test"]["default"]),
            _row("chosen", tf["test"]["chosen"])]
    return out + ["", "Full grid: results/temporal_filter.md.", ""]


def scenario_section(trials: list[dict] | None) -> list[str]:
    out = ["## Scenario trials (section 11: at least 10 trials each; success with denominators)", ""]
    table = {(r["scenario"], r["mode"]): r for r in trial_table(trials or [])}
    out += ["| Scenario | Mode | Success | Collisions | False stops | Trials >= 10 |", "|---|---|---|---|---|---|"]
    seen = set()
    for sc in SCENARIOS:
        rows = [r for (s, _), r in table.items() if s == sc]
        if not rows:
            out.append(f"| {sc} | A | {TBM} | {TBM} | {TBM} | 0/{MIN_TRIALS} |")
        for r in rows:
            seen.add((r["scenario"], r["mode"]))
            n = r["success"]["n"]
            out.append(f"| {sc} | {r['mode']} | {_kn(r['success'])} | {_kn(r['collisions'])} | "
                       f"{_kn(r['false_stops'])} | {'yes' if r['enough_trials'] else f'no ({n}/{MIN_TRIALS})'} |")
    for key, r in table.items():
        if key not in seen:
            out.append(f"| {r['scenario']} | {r['mode']} | {_kn(r['success'])} | {_kn(r['collisions'])} | "
                       f"{_kn(r['false_stops'])} | {'yes' if r['enough_trials'] else 'no'} |")
    mt = mission_target(trials or [])
    res = mt["result"]
    out += ["", f"Mission target (mode A): {mt['target']}, a target to be measured, not a promise. "
                f"Result: {_kn(res) if res['n'] else TBM}; status: **{mt['status']}**.",
            "Repeated runs on one tabletop route are not independent; low collision counts do not establish "
            "real-world safety.", ""]
    return out


def modes_section(rp: dict | None, trials: list[dict] | None) -> list[str]:
    out = ["## Q5 Decision modes A / B / C", ""]
    if not rp or not rp.get("summary"):
        out += [f"Macro F1, per-action recall, unsafe suggestions, rejections, latency p50/p95, timeouts: {TBM}.", ""]
    else:
        from evaluation.replay import markdown as replay_md
        body = replay_md(rp).splitlines()[2:]          # drop its own title; nest its headings
        out += ["#" + ln if ln.startswith("## ") else ln for ln in body]
    costs = cost_per_mission(trials or [])
    out += ["", "Cost per mission (mean of recorded mission_delivery trials; from gateway log / Cost Management):", "",
            "| Mode | Cost per mission (USD) |", "|---|---|"]
    for m in ("A", "B", "C"):
        v = costs.get(m)
        out.append(f"| {m} | {'0 (offline: no cloud calls by design)' if m == 'A' and v is None else _f(v, 4)} |")
    return out + [""]


def runtime_section(rt: dict | None) -> list[str]:
    out = ["## Runtime on the car", "", "| Metric | Value |", "|---|---|"]
    rt = rt or {}
    keys = list(RUNTIME_METRICS) + [k for k in rt if k not in RUNTIME_METRICS]
    return out + [f"| {k} | {rt[k] if k in rt and rt[k] is not None else TBM} |" for k in keys] + [""]


# ---------------------------------------------------------------- plots
def plots(results: Path, tf: dict | None, rp: dict | None) -> list[str]:
    """Optional PNGs; returns markdown image lines. Skipped quietly without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    out_dir = results / "plots"
    lines = []
    if tf and "tune" in tf:
        out_dir.mkdir(parents=True, exist_ok=True)
        g = tf["tune"]["grid"]
        xs = [r["score"]["delay_mean_s"] for r in g]
        ys = [r["score"]["false_per_min"] for r in g]
        fig, ax = plt.subplots(figsize=(6, 4))
        ok = [(x, y) for x, y, r in zip(xs, ys, g) if x is not None and y is not None and r["score"]["missed_critical"] == 0]
        bad = [(x, y) for x, y, r in zip(xs, ys, g) if x is not None and y is not None and r["score"]["missed_critical"] > 0]
        if ok:
            ax.scatter(*zip(*ok), label="no missed ped/barrier")
        if bad:
            ax.scatter(*zip(*bad), marker="x", label="misses ped/barrier")
        ax.set_xlabel("mean delay to confirmation (s)")
        ax.set_ylabel("false events per minute")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "temporal_grid.png", dpi=120)
        plt.close(fig)
        lines.append("![temporal grid](plots/temporal_grid.png)")
    if rp and rp.get("rows"):
        data = {}
        for r in rp["rows"]:
            if r["variant"] != "live" and r.get("latency_s") is not None:
                data.setdefault(f"{r['mode']}/{r['variant']}", []).append(r["latency_s"])
        if data:
            out_dir.mkdir(parents=True, exist_ok=True)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.boxplot(list(data.values()))
            ax.set_xticks(range(1, len(data) + 1), list(data), rotation=30)
            ax.set_ylabel("decision latency (s)")
            fig.tight_layout()
            fig.savefig(out_dir / "latency.png", dpi=120)
            plt.close(fig)
            lines.append("![latency](plots/latency.png)")
    return lines


# ---------------------------------------------------------------- build
def build(results: str | Path, trials_csv: str | Path | None = None, thresholds: str | Path | None = None,
          draw: bool = True) -> str:
    results = Path(results)
    fvi = _load(results / "float_vs_int8.json")
    th_path = Path(thresholds) if thresholds else results / "thresholds.json"
    th = _load(th_path)
    rep = _load(th_path.with_name(th_path.stem + "_report.json"))
    tf = _load(results / "temporal_filter.json")
    rp = _load(results / "replay.json")
    rt = _load(results / "runtime.json")
    tpath = Path(trials_csv) if trials_csv else results / "scenario_trials.csv"
    trials = load_trials(tpath) if tpath.exists() else None
    lines = ["# RouteGuard results", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by evaluation/report.py from the files in `{results.as_posix()}`. "
             f"Every number comes from a result file; \"{TBM}\" means that measurement has not been made yet. "
             "Each figure is reported with its number of trials or events.", ""]
    lines += detector_section(fvi) + temporal_section(tf) + thresholds_section(th, rep) + toy_vs_person_section(fvi)
    lines += scenario_section(trials) + modes_section(rp, trials) + runtime_section(rt)
    if draw:
        img = plots(results, tf, rp)
        if img:
            lines += ["## Plots", ""] + img + [""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--trials", help="filled scenario trials CSV (default <results>/scenario_trials.csv)")
    ap.add_argument("--thresholds", help="thresholds.json (default <results>/thresholds.json)")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    md = build(a.results, a.trials, a.thresholds, draw=not a.no_plots)
    out = Path(a.results) / "RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
