"""Teleop episodes (data/teleop/<episode>/) -> dataset QA report and a LeRobot v3 dataset.

Run on the workstation / Colab after copying data/teleop from the car:

    python training/vla/convert_to_lerobot.py qa      --src data/teleop
    python training/vla/convert_to_lerobot.py convert --src data/teleop --out datasets/picar_teleop \
        --repo-id <hf_user>/picar_teleop [--results success] [--drop-intervened] [--no-rear]

Feature schema (one row per recorded step, at the episode's rate, default 10 Hz):
  observation.images.front   video (H, W, 3)       stale camera steps reuse the previous image
  observation.images.rear    video (H, W, 3)       only if every episode has a rear camera
  observation.state          float32[12]           STATE_NAMES (normalised sensors + camera pose)
  action                     float32[4]            ACTION_NAMES, the EXECUTED command, normalised
  task                       the episode's instruction (LeRobot maps it to a task index)

LeRobot's create()/add_frame()/save_episode()/finalize() API was not verified against the newest
release (see research notes); pin the lerobot version you install and adjust here if it moved.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

STATE_NAMES = ("ultrasonic_norm", "ultrasonic_valid", "closing_speed_norm", "gray_l", "gray_c", "gray_r",
               "line_l", "line_c", "line_r", "cliff", "pan_norm", "tilt_norm")
ACTION_NAMES = ("speed_norm", "steer_norm", "pan_norm", "tilt_norm")
GRAY_MAX = 4095.0


def load_episode(d: Path) -> tuple[dict, list[dict]]:
    """An episode's meta and steps. A torn line (battery cut while recording) is skipped instead of
    making the whole episode unreadable; the recorder promises such a cut loses at most one step."""
    meta = json.loads((d / "episode.json").read_text(encoding="utf-8"))
    steps = []
    for x in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        try:
            s = json.loads(x)
        except ValueError:
            continue
        if isinstance(s, dict):
            steps.append(s)
    return meta, steps


def _num(v, default: float = 0.0) -> float:
    """Finite float or default: NaN/inf/garbage in a log must not reach the training tensors."""
    try:
        out = float(v)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def episodes(src: Path, results: set[str] | None = None) -> list[tuple[Path, dict, list[dict]]]:
    out = []
    for meta_path in sorted(src.glob("*/episode.json")):
        d = meta_path.parent
        try:
            meta, steps = load_episode(d)
        except (OSError, ValueError) as exc:
            print(f"skip {d.name}: unreadable ({exc})")
            continue
        if results and meta.get("result") not in results:
            continue
        out.append((d, meta, steps))
    return out


def state_vector(s: dict) -> list[float]:
    us = _num(s.get("ultrasonic_cm"), math.nan)
    valid = math.isfinite(us) and bool(s.get("sonar_ok", True))
    g = (list(s.get("grayscale") or []) + [0, 0, 0])[:3]
    line = (list(s.get("line") or []) + [0, 0, 0])[:3]
    return [min(max(us, 0.0), 300.0) / 300.0 if valid else 1.0, 1.0 if valid else 0.0,
            max(-100.0, min(100.0, _num(s.get("closing_speed")))) / 100.0,
            *(min(max(_num(v), 0.0), GRAY_MAX) / GRAY_MAX for v in g),
            *(_num(v) for v in line), 1.0 if s.get("cliff") else 0.0,
            _num(s.get("pan")) / 90.0, _num(s.get("tilt")) / 65.0]


def action_vector(s: dict) -> list[float]:
    return [_num(s.get("speed")) / 100.0, _num(s.get("steer")) / 30.0,
            _num(s.get("pan")) / 90.0, _num(s.get("tilt")) / 65.0]


def usable_steps(steps: list[dict], cam: str, drop_intervened: bool,
                 d: Path | None = None) -> list[tuple[dict, str]]:
    """(step, image path) pairs; stale camera steps reuse the last image, steps before the first image are dropped.
    An image that is missing on disk (erased, or lost in a power cut) counts as no fresh frame."""
    out, last = [], None
    for s in steps:
        img = s.get(cam)
        if img and (d is None or (d / img).is_file()):
            last = img
        if last is None:
            continue
        if drop_intervened and s.get("intervention"):
            continue
        out.append((s, last))
    return out


def qa(src: Path) -> dict:
    eps = episodes(src)
    tasks, results = Counter(), Counter()
    total = interv = stale_front = estop = 0
    seconds = 0.0
    no_rear = 0
    for _, meta, steps in eps:
        tasks[meta.get("task", "?")] += 1
        results[meta.get("result") or "unfinished"] += 1
        seconds += float(meta.get("duration_s") or 0.0)
        total += len(steps)
        interv += sum(1 for s in steps if s.get("intervention"))
        stale_front += sum(1 for s in steps if not s.get("front"))
        estop += sum(1 for s in steps if s.get("estop"))
        no_rear += not any(s.get("rear") for s in steps)
    report = {"episodes": len(eps), "steps": total, "minutes": round(seconds / 60, 1),
              "results": dict(results), "episodes_per_task": dict(tasks),
              "intervened_steps_pct": round(100 * interv / total, 1) if total else 0.0,
              "stale_front_pct": round(100 * stale_front / total, 1) if total else 0.0,
              "estop_steps": estop, "episodes_without_rear": no_rear,
              "advice": []}
    for task, n in tasks.items():
        if n < 50:
            report["advice"].append(f"'{task}': {n} episodes - SmolVLA guidance is ~50 per task (25 was not enough)")
    if report["stale_front_pct"] > 20:
        report["advice"].append("many steps have no fresh front frame - lower the record rate or image size")
    if report["intervened_steps_pct"] > 10:
        report["advice"].append("safety layers changed >10% of commands - drive more carefully or use --drop-intervened")
    return report


def convert(src: Path, out: Path, repo_id: str, results: set[str], drop_intervened: bool, use_rear: bool) -> None:
    import numpy as np
    from PIL import Image
    from lerobot.datasets.lerobot_dataset import LeRobotDataset   # pip install lerobot (pin the version)

    eps = episodes(src, results)
    if not eps:
        raise SystemExit("no episodes match - check --src and --results")
    fps = {round(m.get("rate_hz", 10)) for _, m, _ in eps}
    if len(fps) != 1:
        raise SystemExit(f"episodes use different rates {fps}; convert each rate separately")
    has_rear = use_rear and all(any(s.get("rear") for s in st) for _, _, st in eps)
    first = next(((d, img) for d, _, st in eps for _, img in usable_steps(st, "front", False, d)), None)
    if first is None:
        raise SystemExit("no episode has a front camera image")
    h, w = np.asarray(Image.open(first[0] / first[1])).shape[:2]
    features = {
        "observation.images.front": {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": list(STATE_NAMES)},
        "action": {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": list(ACTION_NAMES)},
    }
    if has_rear:
        features["observation.images.rear"] = dict(features["observation.images.front"])
    ds = LeRobotDataset.create(repo_id=repo_id, fps=fps.pop(), features=features, root=out,
                               robot_type="picar_x", use_videos=True)
    n_eps = 0
    for d, meta, steps in eps:
        rows = usable_steps(steps, "front", drop_intervened, d)
        last_rear = None
        if len(rows) < 10:
            print(f"skip {d.name}: only {len(rows)} usable steps")
            continue
        for s, front in rows:
            img = Image.open(d / front).convert("RGB")
            if img.size != (w, h):            # every frame must match the declared feature shape
                img = img.resize((w, h))
            frame = {"observation.images.front": np.asarray(img),
                     "observation.state": np.asarray(state_vector(s), dtype=np.float32),
                     "action": np.asarray(action_vector(s), dtype=np.float32),
                     "task": meta["task"]}
            if has_rear:
                if s.get("rear") and (d / s["rear"]).is_file():
                    last_rear = s["rear"]
                if last_rear is None:
                    frame["observation.images.rear"] = np.zeros((h, w, 3), np.uint8)
                else:
                    frame["observation.images.rear"] = np.asarray(Image.open(d / last_rear).convert("RGB").resize((w, h)))
            ds.add_frame(frame)
        ds.save_episode()
        n_eps += 1
    ds.finalize()          # without this the parquet files are incomplete
    print(f"wrote {n_eps} episodes to {out} (rear camera: {'yes' if has_rear else 'no'})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("qa", help="dataset health report")
    q.add_argument("--src", type=Path, default=Path("data/teleop"))
    c = sub.add_parser("convert", help="write a LeRobot v3 dataset")
    c.add_argument("--src", type=Path, default=Path("data/teleop"))
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--repo-id", required=True)
    c.add_argument("--results", default="success", help="comma-separated: success,failure")
    c.add_argument("--drop-intervened", action="store_true", help="drop steps a safety layer changed")
    c.add_argument("--no-rear", action="store_true")
    a = ap.parse_args()
    if a.cmd == "qa":
        print(json.dumps(qa(a.src), indent=2))
    else:
        convert(a.src, a.out, a.repo_id, set(a.results.split(",")), a.drop_intervened, not a.no_rear)


if __name__ == "__main__":
    main()
