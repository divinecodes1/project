"""INT8 export for the IMX500 and the deploy choice by QUANTIZED mAP (proposal sections 6 and 9).

Why both runs: post-training quantization does not hurt every run equally, and the quantized model
is the one that drives the car. So the best and runner-up float runs (by val mAP@0.5:0.95 in
grid_summary.csv) are exported with format="imx", int8, data=<calib.yaml> (400 of our own training
images), both quantized models are evaluated on the same val split, and the higher quantized
mAP@0.5:0.95 wins.

How the quantized model is evaluated: Ultralytics loads the "<weights>_imx_model/" directory with
its ONNX-IMX backend (the MCT-quantized ONNX, i.e. the same INT8 arithmetic as the packaged
network) and runs its normal val on it. Needs Linux x86-64, Python 3.10-3.12, Java >= 17 (the
exporter installs model-compression-toolkit and imx500-converter itself). If that is not possible
on your machine, use the on-car path in training/README.md ("On-car INT8 evaluation"): run each
.rpk on the IMX500 with record_on_car.py --rpk over the val scenes, label those frames, compute
mAP with evaluate.py, then finish the choice here with --quant-map RUN=VALUE.

    python training/export_imx500.py --summary runs/routeguard/grid_summary.csv \
        --calib data/routeguard_dataset/calib.yaml --data data/routeguard_dataset/routeguard.yaml
    python training/export_imx500.py ... --skip-export --quant-map yolo11n_lr0.001_f0=0.41 ...

Writes <project>/export_summary.json. ultralytics is imported lazily.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

try:
    from training.common import CLASSES, MIN_THRESHOLD
    from training.train_grid import TRAIN_ARGS, rank_runs, read_summary
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.common import CLASSES, MIN_THRESHOLD
    from training.train_grid import TRAIN_ARGS, rank_runs, read_summary


def imx_dir_for(weights: Path) -> Path:
    """Where Ultralytics writes the IMX export: best.pt -> best_imx_model/."""
    return Path(weights).with_name(Path(weights).stem + "_imx_model")


def check_labels(labels_txt: Path) -> str | None:
    """labels.txt must list CLASSES in contract order, or every box on the car gets the wrong name."""
    if not Path(labels_txt).exists():
        return f"{labels_txt} missing"
    got = tuple(ln.strip() for ln in Path(labels_txt).read_text().splitlines() if ln.strip())
    return None if got == CLASSES else f"labels.txt order {got} != contract CLASSES {CLASSES}"


def pick(candidates: list[dict]) -> dict | None:
    """Higher quantized val mAP@0.5:0.95 wins; a tie goes to the better float run (listed first)."""
    ok = [c for c in candidates if c.get("int8_val_map50_95") is not None]
    return max(ok, key=lambda c: (c["int8_val_map50_95"], -candidates.index(c))) if ok else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", default="runs/routeguard/grid_summary.csv")
    ap.add_argument("--calib", required=True, help="calib.yaml from dataset_tools.py calib")
    ap.add_argument("--data", required=True, help="dataset YAML; its val split is used for the quantized mAP")
    ap.add_argument("--top", type=int, default=2, help="how many float runs to quantize (section 9: 2)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-export", action="store_true", help="reuse existing *_imx_model directories")
    ap.add_argument("--quant-map", nargs="*", default=[],
                    help="RUN=VALUE quantized val mAP@0.5:0.95 measured elsewhere (on-car path)")
    ap.add_argument("--out", default=None, help="default: <summary dir>/export_summary.json")
    a = ap.parse_args(argv)

    ranked = rank_runs(read_summary(Path(a.summary)))[: a.top]
    if not ranked:
        print(f"error: no finished runs in {a.summary}", file=sys.stderr)
        return 2
    manual = {k: float(v) for k, v in (s.split("=", 1) for s in a.quant_map)}
    try:
        import ultralytics
        from ultralytics import YOLO
        ul_version = ultralytics.__version__
    except ImportError:
        if not manual:
            print("error: ultralytics not installed (pip install -r training/requirements.txt)", file=sys.stderr)
            return 2
        YOLO, ul_version = None, None

    candidates = []
    for r in ranked:
        weights = Path(r["best_weights"])
        c: dict = {"run": r["run"], "float_weights": str(weights), "float_val_map50": float(r["val_map50"]),
                   "float_val_map50_95": float(r["val_map50_95"]), "imx_dir": str(imx_dir_for(weights)),
                   "int8_val_map50": None, "int8_val_map50_95": None, "int8_eval": None, "error": None}
        try:
            if not a.skip_export:
                out = YOLO(str(weights)).export(format="imx", int8=True, data=a.calib, imgsz=TRAIN_ARGS["imgsz"],
                                                device=a.device)
                c["imx_dir"] = str(out)
            imx = Path(c["imx_dir"])
            c["packer_out"] = str(imx / "packerOut.zip") if (imx / "packerOut.zip").exists() else None
            c["labels_problem"] = check_labels(imx / "labels.txt")
            if r["run"] in manual:
                c.update(int8_val_map50_95=manual[r["run"]], int8_eval="manual (on-car path)")
            else:
                m = YOLO(str(imx), task="detect").val(data=a.data, split="val", imgsz=TRAIN_ARGS["imgsz"],
                                                      plots=False, device=a.device)
                c.update(int8_val_map50=round(float(m.box.map50), 5), int8_val_map50_95=round(float(m.box.map), 5),
                         int8_eval="ultralytics val on the IMX (MCT-quantized ONNX) export")
        except Exception as exc:  # noqa: BLE001 - keep the other candidate
            c["error"] = f"{type(exc).__name__}: {exc}"[:400]
            print(f"{r['run']}: {c['error']}", file=sys.stderr)
        candidates.append(c)

    chosen = pick(candidates)
    summary = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "ultralytics": ul_version,
               "host": f"{platform.system()} {platform.machine()} py{platform.python_version()}",
               "calib": a.calib, "data": a.data, "rule": "max quantized val mAP@0.5:0.95 among the top float runs",
               "min_threshold": MIN_THRESHOLD, "candidates": candidates,
               "chosen": chosen["run"] if chosen else None}
    out = Path(a.out) if a.out else Path(a.summary).with_name("export_summary.json")
    out.write_text(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    for c in candidates:
        print(f"{c['run']}: float {c['float_val_map50_95']} -> int8 {c['int8_val_map50_95']}"
              + (f"  ERROR {c['error']}" if c["error"] else "")
              + (f"  LABELS {c['labels_problem']}" if c.get("labels_problem") else ""))
    if not chosen:
        print("no quantized mAP available: evaluate on the car (README) and rerun with --skip-export --quant-map",
              file=sys.stderr)
        return 1
    if chosen.get("labels_problem"):
        print(f"error: chosen export has a labels problem: {chosen['labels_problem']}", file=sys.stderr)
        return 1
    print(f"deploy: {chosen['run']}  ({chosen['imx_dir']}/packerOut.zip + labels.txt -> imx500-package on the Pi)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
