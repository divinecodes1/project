"""Float vs INT8 detector evaluation on the same validation split (proposal sections 6, 8 and 11).

Why our own matcher: the presentation needs per-class precision/recall AT THE CHOSEN THRESHOLDS,
pedestrian recall for toy figures and people separately (Q4), and the boxes the quantized model
misses but the float model finds; Ultralytics val reports none of these. Both models' predictions
go through the same matcher as thresholds.py (IoU 0.5, greedy by score; 101-point AP), so the mAP
table, the thresholds and the per-source recall agree with each other. Ultralytics val numbers
from export_summary.json can be added as a cross-check column.

    # 1. predictions on val (conf 0.001, so the full PR curve is available)
    python training/evaluate.py predict --model runs/routeguard/<run>/weights/best.pt \
        --manifest <root>/val.txt --out results/pred_float_val.jsonl
    python training/evaluate.py predict --model runs/routeguard/<run>/weights/best_imx_model \
        --manifest <root>/val.txt --out results/pred_int8_val.jsonl
    # 2. table
    python training/evaluate.py report --pred float=results/pred_float_val.jsonl \
        --pred int8=results/pred_int8_val.jsonl --manifest <root>/val.txt \
        --thresholds results/thresholds.json --sources <root>/sources.csv

On-car predictions (record_on_car.py --rpk writes detections.jsonl in the same format) can be
passed as another --pred NAME=path together with a manifest of those labeled frames.
Writes results/float_vs_int8.json and results/float_vs_int8.md.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    from training.common import (CLASSES, MIN_THRESHOLD, Box, RawDetection, SourceTags, image_key, load_ground_truth,
                                 read_manifest, read_predictions, write_predictions)
    from training.thresholds import IOU_RANGE, ClassMatches, average_precision, match_dataset
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.common import (CLASSES, MIN_THRESHOLD, Box, RawDetection, SourceTags, image_key, load_ground_truth,
                                 read_manifest, read_predictions, write_predictions)
    from training.thresholds import IOU_RANGE, ClassMatches, average_precision, match_dataset


def _nanmean(v: list[float]) -> float | None:
    v = [x for x in v if not math.isnan(x)]
    return sum(v) / len(v) if v else None


def at_threshold(m: ClassMatches, t: float) -> tuple[float | None, float | None]:
    keep = m.scores >= t
    tp, n = int(m.tp[keep].sum()), int(keep.sum())
    return (tp / n if n else None), (tp / m.n_gt if m.n_gt else None)


def evaluate_predictions(preds: dict[str, list[RawDetection]], gts: dict[str, list[tuple[int, Box]]],
                         thresholds: dict[str, float], sources: SourceTags) -> dict:
    """mAP@0.5, mAP@0.5:0.95, per-class AP and P/R at thresholds, per-source pedestrian recall."""
    per_iou = {t: match_dataset(preds, gts, t) for t in IOU_RANGE}
    m50, gt_scores = per_iou[0.5]
    classes = {}
    for c in CLASSES:
        aps = [average_precision(per_iou[t][0][c]) for t in IOU_RANGE]
        p, r = at_threshold(m50[c], thresholds[c])
        classes[c] = {"n_gt": m50[c].n_gt, "ap50": None if math.isnan(aps[0]) else aps[0],
                      "ap50_95": _nanmean(aps), "threshold": thresholds[c], "precision": p, "recall": r}
    ped = CLASSES.index("pedestrian")
    found: dict[str, list[int]] = {}
    for key, gt in gts.items():
        for j, (c, _) in enumerate(gt):
            if c != ped:
                continue
            src = sources.source(key, j) or "untagged"
            s = gt_scores[key][j]
            found.setdefault(src, []).append(int(s is not None and s >= thresholds["pedestrian"]))
    return {"map50": _nanmean([classes[c]["ap50"] for c in CLASSES if classes[c]["ap50"] is not None]),
            "map50_95": _nanmean([classes[c]["ap50_95"] for c in CLASSES if classes[c]["ap50_95"] is not None]),
            "classes": classes,
            "pedestrian_recall_by_source": {s: {"n": len(v), "recall": sum(v) / len(v)} for s, v in found.items()},
            "_gt_scores": gt_scores}


def missed_by(a: dict, b: dict, gts: dict[str, list[tuple[int, Box]]], thresholds: dict[str, float]) -> list[dict]:
    """Ground-truth boxes model a finds at its thresholds and model b misses (failure-case examples)."""
    out = []
    for key, gt in gts.items():
        for j, (c, box) in enumerate(gt):
            t = thresholds[CLASSES[c]]
            sa, sb = a["_gt_scores"][key][j], b["_gt_scores"][key][j]
            if sa is not None and sa >= t and (sb is None or sb < t):
                out.append({"image": key, "class": CLASSES[c], "box": [round(v, 4) for v in box],
                            "score_a": round(sa, 3), "score_b": None if sb is None else round(sb, 3)})
    return out


def _f(v: float | None, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def markdown(results: dict[str, dict], split: str, cross: dict[str, dict] | None = None) -> str:
    names = list(results)
    lines = [f"# Detector evaluation on `{split}`", "",
             "| Model | mAP@0.5 | mAP@0.5:0.95 |" + (" Ultralytics val mAP@0.5:0.95 |" if cross else ""),
             "|---|---|---|" + ("---|" if cross else "")]
    for n in names:
        row = f"| {n} | {_f(results[n]['map50'])} | {_f(results[n]['map50_95'])} |"
        if cross:
            row += f" {_f(cross.get(n, {}).get('map50_95'))} |"
        lines.append(row)
    if len(names) == 2:
        a, b = names
        d50 = (None if results[a]["map50_95"] is None or results[b]["map50_95"] is None
               else results[b]["map50_95"] - results[a]["map50_95"])
        lines += ["", f"Quantization cost ({b} - {a}), mAP@0.5:0.95: {_f(d50)}"]
    lines += ["", "| Class | n_gt | threshold | " + " | ".join(f"{n} AP50 | {n} P | {n} R" for n in names) + " |",
              "|---|---|---|" + "---|---|---|" * len(names)]
    for c in CLASSES:
        r0 = results[names[0]]["classes"][c]
        cells = [f"{_f(results[n]['classes'][c]['ap50'])} | {_f(results[n]['classes'][c]['precision'])} | "
                 f"{_f(results[n]['classes'][c]['recall'])}" for n in names]
        lines.append(f"| {c} | {r0['n_gt']} | {r0['threshold']:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "Pedestrian recall by source at the pedestrian threshold:", "",
              "| Source | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    srcs = sorted({s for n in names for s in results[n]["pedestrian_recall_by_source"]})
    for s in srcs:
        cells = []
        for n in names:
            v = results[n]["pedestrian_recall_by_source"].get(s)
            cells.append("n/a" if v is None else f"{v['recall']:.3f} (n={v['n']})")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- predict (needs ultralytics)
def cmd_predict(a: argparse.Namespace) -> int:
    from ultralytics import YOLO
    model = YOLO(a.model, task="detect")
    names = tuple(model.names[i] for i in sorted(model.names))
    if names != CLASSES:
        print(f"error: model classes {names} != contract CLASSES {CLASSES}", file=sys.stderr)
        return 2
    paths = [str(p) for p in read_manifest(Path(a.manifest))]
    preds: dict[str, list[RawDetection]] = {}
    for i in range(0, len(paths), 32):
        for r in model.predict(source=paths[i:i + 32], conf=a.conf, iou=0.7, imgsz=a.imgsz, max_det=300,
                               device=a.device, verbose=False, stream=True):
            b = r.boxes
            preds[image_key(r.path)] = [
                RawDetection(CLASSES[int(c)], float(s), tuple(float(v) for v in box))  # type: ignore[arg-type]
                for box, s, c in zip(b.xyxyn.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy())]
    write_predictions(Path(a.out), preds)
    print(f"wrote {len(preds)} images to {a.out}")
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    gts = load_ground_truth(Path(a.manifest))
    if a.thresholds:
        thresholds = json.loads(Path(a.thresholds).read_text())["thresholds"]
    else:
        thresholds = {c: MIN_THRESHOLD for c in CLASSES}
        print(f"note: no --thresholds; P/R reported at {MIN_THRESHOLD} for every class")
    sources = SourceTags.load(Path(a.sources) if a.sources else None)
    results = {}
    for spec in a.pred:
        name, path = spec.split("=", 1)
        results[name] = evaluate_predictions(read_predictions(Path(path)), gts, thresholds, sources)
    cross = None
    if a.export_summary:
        s = json.loads(Path(a.export_summary).read_text())
        c = next((c for c in s["candidates"] if c["run"] == s["chosen"]), None)
        if c:
            cross = {"float": {"map50_95": c["float_val_map50_95"]}, "int8": {"map50_95": c["int8_val_map50_95"]}}
    names = list(results)
    misses = missed_by(results[names[0]], results[names[1]], gts, thresholds) if len(names) == 2 else []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"manifest": a.manifest, "thresholds": thresholds, "iou_match": 0.5,
               "models": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in results.items()},
               "ultralytics_cross_check": cross,
               f"missed_by_{names[-1]}_found_by_{names[0]}": misses[: a.max_examples]}
    out.write_text(json.dumps(payload, indent=2))
    md = markdown(results, Path(a.manifest).name, cross)
    if misses:
        md += f"\n{len(misses)} boxes found by {names[0]} but missed by {names[1]} (examples in the JSON).\n"
    out.with_suffix(".md").write_text(md)
    print(md)
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--model", required=True, help="best.pt or the *_imx_model directory")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default=None)
    p.set_defaults(fn=cmd_predict)
    p = sub.add_parser("report")
    p.add_argument("--pred", action="append", required=True, help="NAME=predictions.jsonl (float first, then int8)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--thresholds", help="thresholds.json from thresholds.py")
    p.add_argument("--sources", help="sources.csv (toy/person tags)")
    p.add_argument("--export-summary", help="export_summary.json, adds the Ultralytics val cross-check")
    p.add_argument("--out", default="results/float_vs_int8.json")
    p.add_argument("--max-examples", type=int, default=50)
    p.set_defaults(fn=cmd_report)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
