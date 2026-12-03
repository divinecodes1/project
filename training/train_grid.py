"""YOLO11n fine-tune grid for RouteGuard (proposal sections 6 and 9). Workstation / Kaggle / Colab only.

Two-stage training as the course recommends: COCO weights (yolo11n.pt) fine-tuned on our images.
Fixed hyperparameters come from section 9; only lr0 {0.0005, 0.001, 0.002} x freeze {0, 10} is
searched. Every finished run is re-validated on val so the summary holds the val mAP of the
weights that will be exported (best.pt), not a training-time log line. export_imx500.py then
quantizes the best and runner-up float runs and deploys the one with the higher QUANTIZED mAP.

    python training/train_grid.py --data data/routeguard_dataset/routeguard.yaml
    python training/train_grid.py --data ... --only 0.001:0             # week-2 pilot: one run
    python training/train_grid.py --data ... --model yolov8n.pt         # fallback architecture
    python training/train_grid.py --data ... --dry-run                  # print the runs, train nothing

Writes <project>/grid_summary.csv (default runs/routeguard/grid_summary.csv). ultralytics is
imported lazily so the planning code is testable without it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

GRID_LR0 = (0.0005, 0.001, 0.002)
GRID_FREEZE = (0, 10)
# Section 9, fixed. optimizer is explicit so Ultralytics does not replace lr0 with its "auto" choice.
TRAIN_ARGS: dict[str, object] = {
    "imgsz": 640, "epochs": 150, "patience": 30, "batch": 16, "optimizer": "AdamW", "cos_lr": True,
    "warmup_epochs": 3, "fliplr": 0.0, "hsv_v": 0.5, "mosaic": 1.0, "close_mosaic": 10,
    "seed": 0, "deterministic": True,
}
SUMMARY_FIELDS = ("run", "model", "lr0", "freeze", "status", "val_map50", "val_map50_95", "best_weights",
                  "seconds", "ultralytics", "error")


def run_name(model: str, lr0: float, freeze: int) -> str:
    return f"{Path(model).stem}_lr{lr0:g}_f{freeze}"


def grid(only: list[str] | None = None) -> list[tuple[float, int]]:
    """The 3 x 2 grid, or the subset given as 'lr0:freeze' strings."""
    full = [(lr, fr) for lr in GRID_LR0 for fr in GRID_FREEZE]
    if not only:
        return full
    want = [(float(s.split(":")[0]), int(s.split(":")[1])) for s in only]
    return [g for g in full if g in want] + [g for g in want if g not in full]


def train_kwargs(data: str, lr0: float, freeze: int, project: str, name: str, **overrides: object) -> dict:
    kw = dict(TRAIN_ARGS)
    kw.update({"data": data, "lr0": lr0, "freeze": freeze, "project": project,
               "name": name, "exist_ok": True, "plots": True})
    kw.update({k: v for k, v in overrides.items() if v is not None})
    return kw


def read_summary(path: Path) -> list[dict[str, str]]:
    if not Path(path).exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_summary(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in SUMMARY_FIELDS})


def rank_runs(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Finished runs, best float val mAP@0.5:0.95 first (ties: higher mAP@0.5, then name)."""
    ok = [r for r in rows if r.get("status") == "ok" and r.get("val_map50_95") not in ("", None)]
    return sorted(ok, key=lambda r: (-float(r["val_map50_95"]), -float(r["val_map50"] or 0), r["run"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset YAML from dataset_tools.py yaml")
    ap.add_argument("--model", default="yolo11n.pt", help="start weights; yolov8n.pt is the fallback")
    ap.add_argument("--project", default="runs/routeguard")
    ap.add_argument("--only", nargs="*", help="subset of runs as lr0:freeze, e.g. 0.001:0")
    ap.add_argument("--device", default=None, help="e.g. 0, cpu (default: Ultralytics picks)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="override 16 only if it does not fit the GPU")
    ap.add_argument("--epochs", type=int, default=None, help="SMOKE TESTS ONLY; section 9 fixes 150")
    ap.add_argument("--skip-done", action="store_true", help="re-validate runs whose best.pt exists, do not retrain")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    summary_path = Path(a.project) / "grid_summary.csv"
    plan = grid(a.only)
    for lr0, freeze in plan:
        name = run_name(a.model, lr0, freeze)
        print(name, json.dumps(train_kwargs(a.data, lr0, freeze, a.project, name, device=a.device,
                                            workers=a.workers, batch=a.batch, epochs=a.epochs)))
    if a.dry_run:
        return 0
    if a.epochs is not None:
        print(f"WARNING: epochs={a.epochs} overrides section 9 (150); do not report these runs as results")

    import ultralytics
    from ultralytics import YOLO

    rows = {r["run"]: r for r in read_summary(summary_path)}
    for lr0, freeze in plan:
        name = run_name(a.model, lr0, freeze)
        run_dir = Path(a.project) / name
        best = run_dir / "weights" / "best.pt"
        row: dict = {"run": name, "model": a.model, "lr0": lr0, "freeze": freeze,
                     "ultralytics": ultralytics.__version__}
        t0 = time.time()
        try:
            if not (a.skip_done and best.exists()):
                YOLO(a.model).train(**train_kwargs(a.data, lr0, freeze, a.project, name, device=a.device,
                                                   workers=a.workers, batch=a.batch, epochs=a.epochs))
            m = YOLO(str(best)).val(data=a.data, split="val", imgsz=TRAIN_ARGS["imgsz"], batch=16,
                                    device=a.device, plots=False, project=a.project, name=name + "_val",
                                    exist_ok=True)
            row.update(status="ok", val_map50=round(float(m.box.map50), 5), val_map50_95=round(float(m.box.map), 5),
                       best_weights=str(best))
        except Exception as exc:  # noqa: BLE001 - one failed run must not lose the others
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}"[:300])
            print(f"{name}: FAILED {exc}", file=sys.stderr)
        row["seconds"] = round(time.time() - t0)
        rows[name] = row
        write_summary(summary_path, list(rows.values()))       # after every run: survives a killed session
    ranked = rank_runs([{k: str(v) for k, v in r.items()} for r in rows.values()])
    print(f"wrote {summary_path}")
    for i, r in enumerate(ranked[:2]):
        print(f"{'best' if i == 0 else 'runner-up'}: {r['run']} float val mAP@0.5:0.95={r['val_map50_95']}")
    return 0 if ranked else 1


if __name__ == "__main__":
    sys.exit(main())
