"""Per-class confidence thresholds from the QUANTIZED model's validation PR curves (proposal section 8).

Why per class: a missed pedestrian lets the car drive on, a false Station B ends the mission early.
So hazards (pedestrian, barrier, parcel) take argmax F2 subject to recall >= 0.90, markers
(station_a, station_b, junction) take argmax F0.5 subject to precision >= 0.90, and nothing goes
below MIN_THRESHOLD (0.25): the k-of-n track filter, not a near-zero threshold, buys recall. If a
constraint cannot be met we keep the candidate closest to it, flag it, and report the trade-off.

The core is pure numpy: matching (IoU 0.5, greedy by score, same class), PR curves, AP and the
threshold rule. evaluate.py reuses it, so the mAP table and the thresholds come from one matcher.

    python training/thresholds.py --pred results/pred_int8_val.jsonl --manifest <root>/val.txt \
        --detector-version yolo11n-rg-lr0.001-f0-int8 --out results/thresholds.json --plots results/pr
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    from training.common import (CLASSES, HAZARDS, MIN_THRESHOLD, Box, RawDetection, iou_xyxy, load_ground_truth,
                                 read_predictions)
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.common import (CLASSES, HAZARDS, MIN_THRESHOLD, Box, RawDetection, iou_xyxy, load_ground_truth,
                                 read_predictions)

TARGET = 0.90                  # recall floor for hazards, precision floor for markers
FALLBACK_THRESHOLD = 0.5       # contract TrackerConfig default, used only when a class has no data
IOU_RANGE = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))   # mAP@0.5:0.95


def rule_for(cls: str) -> str:
    return "F2" if cls in HAZARDS else "F0.5"


@dataclass
class ClassMatches:
    """All predictions of one class over the evaluation set, and the number of ground-truth boxes."""
    scores: np.ndarray
    tp: np.ndarray
    n_gt: int


# ---------------------------------------------------------------- matching
def match_image(preds: list[tuple[int, float, Box]], gts: list[tuple[int, Box]],
                iou_thr: float = 0.5) -> tuple[list[bool], list[float | None]]:
    """Greedy by score: each prediction takes the unmatched same-class ground truth with the highest
    IoU >= iou_thr. Returns (tp flag per prediction, matching score per ground truth or None).

    Because matching is greedy by score, a ground truth is found at threshold t exactly when its
    matching score is >= t, which gives recall at any threshold (and per source) without rematching.
    """
    tp = [False] * len(preds)
    gt_score: list[float | None] = [None] * len(gts)
    for i in sorted(range(len(preds)), key=lambda j: -preds[j][1]):
        c, s, box = preds[i]
        best, best_iou = -1, iou_thr
        for j, (gc, gbox) in enumerate(gts):
            if gc != c or gt_score[j] is not None:
                continue
            v = iou_xyxy(box, gbox)
            if v >= best_iou:
                best, best_iou = j, v
        if best >= 0:
            tp[i], gt_score[best] = True, s
    return tp, gt_score


def to_ids(dets: list[RawDetection]) -> list[tuple[int, float, Box]]:
    idx = {c: i for i, c in enumerate(CLASSES)}
    return [(idx[d.label], float(d.score), tuple(d.box)) for d in dets if d.label in idx]  # type: ignore[misc]


def match_dataset(preds: dict[str, list[RawDetection]], gts: dict[str, list[tuple[int, Box]]],
                  iou_thr: float = 0.5) -> tuple[dict[str, ClassMatches], dict[str, list[float | None]]]:
    """Matches every image in gts (images without predictions count as all-missed; predictions for
    images outside gts are ignored). Returns per-class matches and per-image ground-truth scores."""
    scores: dict[str, list[float]] = {c: [] for c in CLASSES}
    tps: dict[str, list[bool]] = {c: [] for c in CLASSES}
    n_gt = {c: 0 for c in CLASSES}
    gt_scores: dict[str, list[float | None]] = {}
    for key, gt in gts.items():
        p = to_ids(preds.get(key, []))
        tp, gs = match_image(p, gt, iou_thr)
        gt_scores[key] = gs
        for (c, s, _), t in zip(p, tp):
            scores[CLASSES[c]].append(s)
            tps[CLASSES[c]].append(t)
        for c, _ in gt:
            n_gt[CLASSES[c]] += 1
    return ({c: ClassMatches(np.asarray(scores[c], float), np.asarray(tps[c], bool), n_gt[c]) for c in CLASSES},
            gt_scores)


# ---------------------------------------------------------------- curves
def pr_curve(m: ClassMatches) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(thresholds desc, precision, recall) at each distinct score; operating at t keeps score >= t."""
    if len(m.scores) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    order = np.argsort(-m.scores, kind="stable")
    s, tp = m.scores[order], m.tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]     # last index of each run of equal scores
    precision = ctp[last] / (ctp[last] + cfp[last])
    recall = ctp[last] / m.n_gt if m.n_gt else np.zeros(len(last))
    return s[last], precision, recall


def average_precision(m: ClassMatches) -> float:
    """101-point interpolated AP (COCO / Ultralytics style). NaN when the class has no ground truth."""
    if m.n_gt == 0:
        return float("nan")
    _, p, r = pr_curve(m)
    if len(p) == 0:
        return 0.0
    p_env = np.maximum.accumulate(p[::-1])[::-1]             # precision envelope
    grid = np.linspace(0, 1, 101)
    idx = np.searchsorted(r, grid, side="left")
    return float(np.mean([p_env[i] if i < len(p_env) else 0.0 for i in idx]))


def f_beta(p: np.ndarray | float, r: np.ndarray | float, beta: float) -> np.ndarray:
    p, r = np.asarray(p, float), np.asarray(r, float)
    b2 = beta * beta
    den = b2 * p + r
    return np.where(den > 0, (1 + b2) * p * r / np.where(den > 0, den, 1), 0.0)


def choose_threshold(m: ClassMatches, rule: str, min_threshold: float = MIN_THRESHOLD,
                     target: float = TARGET) -> dict:
    """Pick one class's operating point. rule 'F2': max F2 with recall >= target; 'F0.5': max F0.5
    with precision >= target. Unmet -> the candidate closest to the constraint, constraint_met False."""
    thr, p, r = pr_curve(m)
    ok = thr >= min_threshold
    thr, p, r = thr[ok], p[ok], r[ok]
    if m.n_gt == 0 or len(thr) == 0:
        return {"threshold": max(FALLBACK_THRESHOLD, min_threshold), "precision": None, "recall": None,
                "f": None, "rule": rule, "constraint_met": False, "n_gt": m.n_gt,
                "note": "no ground truth or no predictions >= min threshold; default kept, collect more data"}
    beta, constrained = (2.0, r) if rule == "F2" else (0.5, p)
    f = f_beta(p, r, beta)
    meets = constrained >= target - 1e-12
    if meets.any():
        cand = np.nonzero(meets)[0]
        i = int(cand[np.argmax(f[cand])])                    # ties: first = highest threshold
        note = ""
    else:
        best = constrained.max()
        cand = np.nonzero(constrained >= best - 1e-12)[0]
        i = int(cand[np.argmax(f[cand])])
        what = "recall" if rule == "F2" else "precision"
        note = f"{what} >= {target} not reachable at threshold >= {min_threshold}; best {what} {best:.3f} chosen"
    t = max(min_threshold, math.floor(float(thr[i]) * 1e4) / 1e4)   # round down so the chosen box still passes
    return {"threshold": t, "precision": float(p[i]), "recall": float(r[i]), "f": float(f[i]), "rule": rule,
            "constraint_met": bool(meets.any()), "n_gt": m.n_gt, "note": note}


def choose_all(matches: dict[str, ClassMatches], min_threshold: float = MIN_THRESHOLD) -> dict[str, dict]:
    return {c: choose_threshold(matches[c], rule_for(c), min_threshold) for c in CLASSES}


def thresholds_json(chosen: dict[str, dict], detector_version: str) -> dict:
    """Exactly the contract's thresholds.json format (details go to the separate report)."""
    return {"detector_version": detector_version,
            "thresholds": {c: round(chosen[c]["threshold"], 4) for c in CLASSES},
            "chosen_on": "val", "rule": {c: chosen[c]["rule"] for c in CLASSES},
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def plot_pr(matches: dict[str, ClassMatches], chosen: dict[str, dict], out_dir: Path, title: str) -> list[Path]:
    """One PR curve per class with the chosen operating point. Skipped if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("note: matplotlib not installed, PR plots skipped")
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in CLASSES:
        _, p, r = pr_curve(matches[c])
        fig, ax = plt.subplots(figsize=(4.5, 4), dpi=150)
        ax.plot(r, p, color="#2a6fdb", linewidth=2)
        ch = chosen[c]
        if ch["recall"] is not None:
            ax.plot([ch["recall"]], [ch["precision"]], "o", color="#1b1b1b", markersize=8)
            ax.annotate(f"t={ch['threshold']:.2f}\nP={ch['precision']:.2f} R={ch['recall']:.2f}",
                        (ch["recall"], ch["precision"]), textcoords="offset points", xytext=(-10, -28),
                        fontsize=8, ha="right")
        if ch["rule"] == "F2":
            ax.axvline(TARGET, color="#9a9a9a", linewidth=1, linestyle="--")
        else:
            ax.axhline(TARGET, color="#9a9a9a", linewidth=1, linestyle="--")
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xlabel="recall", ylabel="precision",
               title=f"{c} ({ch['rule']}, n_gt={matches[c].n_gt}) - {title}")
        ax.title.set_fontsize(9)
        ax.grid(color="#e6e6e6", linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = out_dir / f"pr_{c}.png"
        fig.savefig(path)
        plt.close(fig)
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="QUANTIZED model predictions on val (JSONL, conf >= 0.001)")
    ap.add_argument("--manifest", required=True, help="val.txt (never the test split)")
    ap.add_argument("--detector-version", required=True)
    ap.add_argument("--out", default="results/thresholds.json")
    ap.add_argument("--plots", default="results/pr")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args(argv)
    if Path(a.manifest).name.startswith("test"):
        print("error: thresholds are chosen on validation data; the test split is never used for tuning",
              file=sys.stderr)
        return 2
    gts = load_ground_truth(Path(a.manifest))
    preds = read_predictions(Path(a.pred))
    unmatched = len(set(preds) - set(gts))
    if unmatched:
        print(f"note: {unmatched} predicted images are not in {a.manifest} and are ignored")
    matches, _ = match_dataset(preds, gts, a.iou)
    chosen = choose_all(matches)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(thresholds_json(chosen, a.detector_version), indent=2))
    report = {"detector_version": a.detector_version, "pred": str(a.pred), "manifest": str(a.manifest),
              "iou": a.iou, "min_threshold": MIN_THRESHOLD, "target": TARGET, "classes": chosen}
    out.with_name(out.stem + "_report.json").write_text(json.dumps(report, indent=2))
    plot_pr(matches, chosen, Path(a.plots), a.detector_version)
    for c in CLASSES:
        ch = chosen[c]
        pr = "n/a" if ch["recall"] is None else f"P={ch['precision']:.3f} R={ch['recall']:.3f}"
        flag = "" if ch["constraint_met"] else "  [CONSTRAINT NOT MET] " + ch["note"]
        print(f"{c:11s} {ch['rule']:4s} t={ch['threshold']:.4f} {pr}{flag}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
