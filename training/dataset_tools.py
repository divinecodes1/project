"""RouteGuard dataset tools (proposal section 5): thin, split, yaml, check, calib, review-sample, blur-faces.

Why these exist: the detector is only as honest as its data. Near-duplicate video frames inflate the
dataset (thin), the same scene or person in train and test inflates the metrics (split by group,
frozen test), a wrong class order or unnormalised box silently ruins training (yaml, check), and the
INT8 calibration must use our own training images (calib). Layout: see training/common.py.

    python training/dataset_tools.py thin  --root R --session S [--max-fps 2] [--dry-run]
    python training/dataset_tools.py thin  --root R --session S --video clip.mp4
    python training/dataset_tools.py split --root R [--seed 0] [--freeze-test]
    python training/dataset_tools.py yaml  --root R
    python training/dataset_tools.py check --root R
    python training/dataset_tools.py calib --root R [--n 400]
    python training/dataset_tools.py review-sample --root R [--fraction 0.10]
    python training/dataset_tools.py blur-faces --src DIR --dst DIR

cv2 is imported only by the subcommands that need it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

try:
    from training.common import (CLASSES, DEFAULT_DATASET, IMAGE_EXTS, ROOT, SourceTags, image_key, label_path_for,
                                 parse_label_line, read_manifest, read_sessions, write_manifest)
except ImportError:  # run as a script: python training/dataset_tools.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.common import (CLASSES, DEFAULT_DATASET, IMAGE_EXTS, ROOT, SourceTags, image_key, label_path_for,
                                 parse_label_line, read_manifest, read_sessions, write_manifest)

SPLITS = ("train", "val", "test")
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
FROZEN = "test.frozen.json"
TS_RE = re.compile(r"_(\d+)ms$")          # record_on_car.py names: <session>_<seq>_<t_ms>ms.jpg
MIN_BOX = 1e-3                             # normalised; < ~0.6 px at 640 is a slip of the mouse
EDGE_EPS = 1e-3


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# ---------------------------------------------------------------- thin
def thin_indices(timestamps_s: list[float], max_fps: float = 2.0) -> list[int]:
    """Indices to keep so that kept frames are at least 1/max_fps apart (input in any order)."""
    gap = 1.0 / max_fps
    keep, last = [], None
    for i in sorted(range(len(timestamps_s)), key=lambda j: timestamps_s[j]):
        if last is None or timestamps_s[i] - last >= gap - 1e-9:
            keep.append(i)
            last = timestamps_s[i]
    return sorted(keep)


def frame_time_s(path: Path) -> float | None:
    m = TS_RE.search(path.stem)
    return int(m.group(1)) / 1000.0 if m else None


def cmd_thin(a: argparse.Namespace) -> int:
    root = Path(a.root)
    folder = root / "images" / a.session
    if a.video:
        return _thin_video(Path(a.video), folder, a.session, a.max_fps)
    images = list_images(folder)
    ts = [frame_time_s(p) for p in images]
    if any(t is None for t in ts):
        print(f"error: {sum(t is None for t in ts)} files in {folder} carry no '_<t>ms' timestamp", file=sys.stderr)
        return 2
    keep = set(thin_indices([float(t) for t in ts], a.max_fps))  # type: ignore[arg-type]
    dropped = [p for i, p in enumerate(images) if i not in keep]
    print(f"{a.session}: keep {len(keep)} of {len(images)} (max {a.max_fps} frames/s)")
    if a.dry_run:
        return 0
    out = root / "thinned" / a.session          # moved, not deleted: thinning is reversible
    out.mkdir(parents=True, exist_ok=True)
    for p in dropped:
        shutil.move(str(p), out / p.name)
        lbl = label_path_for(p)
        if lbl.exists():
            shutil.move(str(lbl), out / lbl.name)
    return 0


def _thin_video(video: Path, folder: Path, session: str, max_fps: float) -> int:
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"error: cannot open {video}", file=sys.stderr)
        return 2
    folder.mkdir(parents=True, exist_ok=True)
    last, n, seq = None, 0, 0
    while True:
        ok, frame = cap.read()                      # BGR, which is what imwrite expects
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if last is None or t - last >= 1.0 / max_fps - 1e-9:
            cv2.imwrite(str(folder / f"{session}_{seq:05d}_{int(t * 1000):08d}ms.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            last, n = t, n + 1
        seq += 1
    cap.release()
    print(f"{session}: wrote {n} of {seq} video frames to {folder}")
    return 0


# ---------------------------------------------------------------- split
def _people(row: dict[str, str]) -> list[str]:
    return [p.strip() for p in re.split(r"[;,]", row.get("persons", "") or "") if p.strip()]


def session_groups(sessions: list[dict[str, str]]) -> list[list[str]]:
    """Sessions linked by the same scene, a shared person or the same explicit 'group' end up in one
    group (union-find), so no scene and no person can appear in two splits."""
    ids = [r["session_id"] for r in sessions]
    parent = {s: s for s in ids}

    def find(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    first: dict[str, str] = {}
    for r in sessions:
        keys = [f"scene:{r.get('scene', '').strip()}"] if r.get("scene", "").strip() else []
        keys += [f"person:{p}" for p in _people(r)]
        if r.get("group", "").strip():
            keys.append(f"group:{r['group'].strip()}")
        for k in keys:
            if k in first:
                parent[find(r["session_id"])] = find(first[k])
            else:
                first[k] = r["session_id"]
    groups: dict[str, list[str]] = {}
    for s in ids:
        groups.setdefault(find(s), []).append(s)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def assign_splits(sessions: list[dict[str, str]], counts: dict[str, int], seed: int = 0,
                  frozen_test: set[str] | None = None) -> tuple[dict[str, str], list[str]]:
    """Session -> split, filling 70/15/15 by image count with whole groups (deterministic for a seed).

    With a frozen test split, its sessions stay in test; any other session that shares a group with
    them is excluded (it would leak into train/val) and returned in the second list.
    """
    groups = session_groups(sessions)
    out: dict[str, str] = {}
    excluded: list[str] = []
    splits = list(SPLITS)
    if frozen_test:
        free = []
        for g in groups:
            if frozen_test & set(g):
                for s in g:
                    if s in frozen_test:
                        out[s] = "test"
                    else:
                        excluded.append(s)
            else:
                free.append(g)
        groups, splits = free, ["train", "val"]
    if len(groups) < len(splits):
        raise ValueError(f"{len(groups)} independent session groups, need at least {len(splits)}: "
                         "record more sessions with different scenes and people")
    rng = random.Random(seed)
    rng.shuffle(groups)
    groups.sort(key=lambda g: -sum(counts.get(s, 0) for s in g))     # stable: ties keep the shuffled order
    total = sum(counts.get(s, 0) for g in groups for s in g)
    norm = sum(FRACTIONS[s] for s in splits)
    have = {s: 0 for s in splits}
    for i, g in enumerate(groups):
        n = sum(counts.get(s, 0) for s in g)
        empty = [s for s in splits if have[s] == 0]
        if len(groups) - i <= len(empty):           # make sure every split gets at least one group
            target = empty[0]
        else:
            target = max(splits, key=lambda s: FRACTIONS[s] / norm * total - have[s])
        have[target] += n
        for s in g:
            out[s] = target
    return out, sorted(excluded)


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmd_split(a: argparse.Namespace) -> int:
    root = Path(a.root)
    sessions = read_sessions(root)
    known = {r["session_id"] for r in sessions}
    on_disk = sorted(p.name for p in (root / "images").iterdir() if p.is_dir()) if (root / "images").exists() else []
    missing = [s for s in on_disk if s not in known]
    if missing:
        print(f"error: sessions without a sessions.csv row (scene/persons unknown): {missing}", file=sys.stderr)
        return 2
    sessions = [r for r in sessions if r["session_id"] in on_disk]
    images = {s: list_images(root / "images" / s) for s in on_disk}
    counts = {s: len(v) for s, v in images.items()}

    frozen_path, test_txt = root / FROZEN, root / "test.txt"
    frozen = None
    if frozen_path.exists():
        frozen = json.loads(frozen_path.read_text())
        if not test_txt.exists() or _sha256(test_txt) != frozen["sha256"]:
            print("error: test.txt does not match test.frozen.json; the frozen test split must not change",
                  file=sys.stderr)
            return 2
    try:
        assign, excluded = assign_splits(sessions, counts, a.seed, set(frozen["sessions"]) if frozen else None)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for split in SPLITS:
        if split == "test" and frozen:
            continue                                    # never rewritten once frozen
        write_manifest(root / f"{split}.txt", [p for s, sp in assign.items() if sp == split for p in images[s]], root)
    n = {sp: sum(counts[s] for s, x in assign.items() if x == sp) for sp in SPLITS}
    total = max(1, sum(n.values()))
    summary = {"seed": a.seed, "sessions": assign, "excluded_sessions": excluded, "images": n,
               "fractions": {sp: round(n[sp] / total, 3) for sp in SPLITS}, "groups": session_groups(sessions),
               "test_frozen": bool(frozen), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (root / "split_manifest.json").write_text(json.dumps(summary, indent=2))
    if a.freeze_test and not frozen:
        frozen_path.write_text(json.dumps({"sessions": sorted(s for s, x in assign.items() if x == "test"),
                                           "sha256": _sha256(test_txt), "images": n["test"],
                                           "created": summary["created"]}, indent=2))
        print("test split frozen")
    print(f"split: {n} images, fractions {summary['fractions']}")
    if excluded:
        print(f"warning: excluded (share a scene/person with the frozen test split): {excluded}")
    return 0


# ---------------------------------------------------------------- yaml
def dataset_yaml(path_field: str, classes: tuple[str, ...] = CLASSES) -> str:
    lines = ["# RouteGuard dataset - generated by training/dataset_tools.py yaml.",
             "# Class order is picar_os/routeguard/contract.py CLASSES; labels.txt on the car must match.",
             f"path: {path_field}", "train: train.txt", "val: val.txt", "test: test.txt",
             f"nc: {len(classes)}", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(classes)]
    return "\n".join(lines) + "\n"


def cmd_yaml(a: argparse.Namespace) -> int:
    root = Path(a.root)
    out = root / "routeguard.yaml"
    out.write_text(dataset_yaml(a.path or root.resolve().as_posix()))
    print(f"wrote {out}")
    return 0


# ---------------------------------------------------------------- check
def check_label_text(text: str, n_classes: int = len(CLASSES)) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Parses one label file and returns (valid rows, problems). Catches the mistakes from last term:
    pixel instead of normalised coordinates, xyxy instead of cx,cy,w,h, zero-size boxes, bad ids."""
    rows, problems = [], []
    for i, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            c, cx, cy, w, h = parse_label_line(line)
        except ValueError as exc:
            problems.append(f"line {i}: malformed ({exc})")
            continue
        if not 0 <= c < n_classes:
            problems.append(f"line {i}: class id {c} out of range 0..{n_classes - 1}")
            continue
        if max(cx, cy, w, h) > 1.0 + EDGE_EPS or min(cx, cy, w, h) < 0.0:
            problems.append(f"line {i}: not normalised to 0..1 ({cx:g} {cy:g} {w:g} {h:g})")
            continue
        if w < MIN_BOX or h < MIN_BOX:
            problems.append(f"line {i}: degenerate box (w={w:g}, h={h:g})")
            continue
        if cx - w / 2 < -EDGE_EPS or cy - h / 2 < -EDGE_EPS or cx + w / 2 > 1 + EDGE_EPS or cy + h / 2 > 1 + EDGE_EPS:
            problems.append(f"line {i}: box extends outside the image (xyxy written as cx,cy,w,h?)")
            continue
        rows.append((c, cx, cy, w, h))
        problems += [f"line {i}: duplicate of line {j}" for j, r in enumerate(rows[:-1]) if r == rows[-1]]
    return rows, problems


def check_dataset(root: Path, sources: SourceTags) -> dict:
    root = Path(root)
    images = list_images(root / "images")
    image_labels = {label_path_for(p).resolve() for p in images}
    labels = sorted(p for p in (root / "labels").rglob("*.txt")) if (root / "labels").exists() else []
    errors: dict[str, list[str]] = {}
    per_class: Counter = Counter()
    ped_source: Counter = Counter()
    unlabeled, empty = [], 0
    for img in images:
        lbl = label_path_for(img)
        if not lbl.exists():
            unlabeled.append(image_key(img))
            continue
        rows, problems = check_label_text(lbl.read_text())
        if problems:
            errors[image_key(img)] = problems
        if not rows:
            empty += 1
        for i, (c, *_rest) in enumerate(rows):
            per_class[CLASSES[c]] += 1
            if CLASSES[c] == "pedestrian":
                ped_source[sources.source(image_key(img), i) or "untagged"] += 1
    orphans = [str(p.relative_to(root)) for p in labels if p.resolve() not in image_labels]
    return {"images": len(images), "labeled": len(images) - len(unlabeled), "empty_negatives": empty,
            "unlabeled": unlabeled, "orphan_labels": orphans, "errors": errors,
            "boxes_per_class": {c: per_class.get(c, 0) for c in CLASSES},
            "pedestrian_boxes_by_source": dict(ped_source)}


def cmd_check(a: argparse.Namespace) -> int:
    root = Path(a.root)
    rep = check_dataset(root, SourceTags.load(Path(a.sources) if a.sources else root / "sources.csv"))
    (root / "qa_report.json").write_text(json.dumps(rep, indent=2))
    print(f"images {rep['images']}, labeled {rep['labeled']}, empty (negatives) {rep['empty_negatives']}")
    print("boxes per class:", rep["boxes_per_class"])
    print("pedestrian boxes by source:", rep["pedestrian_boxes_by_source"])
    low = [c for c, n in rep["boxes_per_class"].items() if n < 150]
    if low:
        print(f"note: under the ~150 boxes/class target (section 5): {low}")
    if rep["pedestrian_boxes_by_source"].get("untagged"):
        print("warning: pedestrian boxes without a toy/person tag in sources.csv")
    if rep["unlabeled"]:
        print(f"warning: {len(rep['unlabeled'])} images without a label file (write an empty .txt for negatives)")
    for k, probs in rep["errors"].items():
        for p in probs:
            print(f"ERROR {k}: {p}")
    for o in rep["orphan_labels"]:
        print(f"ERROR orphan label (no image): {o}")
    return 1 if rep["errors"] or rep["orphan_labels"] else 0


# ---------------------------------------------------------------- calib / review
def sample_paths(paths: list[Path], n: int, seed: int = 0) -> list[Path]:
    paths = sorted(paths)
    return sorted(random.Random(seed).sample(paths, min(n, len(paths))))


def cmd_calib(a: argparse.Namespace) -> int:
    root = Path(a.root)
    train = read_manifest(root / "train.txt")
    picked = sample_paths(train, a.n, a.seed)
    if len(picked) < 300:
        print(f"warning: only {len(picked)} calibration images; the course minimum is 300")
    write_manifest(root / "calib.txt", picked, root)
    # Ultralytics' IMX export reads calibration images from the YAML's val entry, so both point at calib.txt.
    text = dataset_yaml(a.path or root.resolve().as_posix()).replace("val: val.txt", "val: calib.txt")
    (root / "calib.yaml").write_text(text.replace("train: train.txt", "train: calib.txt"))
    seen = Counter()
    for p in picked:
        lbl = label_path_for(p)
        if lbl.exists():
            seen.update(CLASSES[r[0]] for r in check_label_text(lbl.read_text())[0])
    missing = [c for c in CLASSES if not seen[c]]
    print(f"calib: {len(picked)} images from train; boxes {dict(seen)}")
    if missing:
        print(f"warning: classes missing from the calibration set: {missing}")
    return 0


def cmd_review_sample(a: argparse.Namespace) -> int:
    """10 % second-review sample, stratified by session, written as a sheet to fill in."""
    root = Path(a.root)
    rows = []
    for s in sorted(p for p in (root / "images").iterdir() if p.is_dir()):
        imgs = list_images(s)
        k = max(1, round(len(imgs) * a.fraction)) if imgs else 0
        rows += [image_key(p) for p in sample_paths(imgs, k, a.seed)]
    out = root / "review_sample.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "reviewer", "agree", "disagreement", "resolution"])
        w.writerows([r, "", "", "", ""] for r in rows)
    print(f"wrote {len(rows)} images to {out}")
    return 0


# ---------------------------------------------------------------- blur faces
def cmd_blur_faces(a: argparse.Namespace) -> int:
    import cv2
    src, dst = Path(a.src).resolve(), Path(a.dst).resolve()
    if src == dst or src in dst.parents or dst in src.parents:
        print("error: write blurred copies to a separate folder, never over the originals", file=sys.stderr)
        return 2
    if not hasattr(cv2, "CascadeClassifier"):
        print(f"error: OpenCV {cv2.__version__} has no Haar cascades (moved out of the main package in 5.x); "
              "pip install 'opencv-python<5'", file=sys.stderr)
        return 2
    cascade = cv2.CascadeClassifier(str(Path(a.cascade)))
    if cascade.empty():
        print(f"error: cannot load {a.cascade}", file=sys.stderr)
        return 2
    n_img = n_face = 0
    for p in list_images(src):
        img = cv2.imread(str(p))                            # BGR in, BGR out
        if img is None:
            continue
        gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        for (x, y, w, h) in cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20)):
            pad = int(0.25 * max(w, h))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(img.shape[1], x + w + pad), min(img.shape[0], y + h + pad)
            k = max(31, (max(x1 - x0, y1 - y0) // 2) | 1)
            img[y0:y1, x0:x1] = cv2.GaussianBlur(img[y0:y1, x0:x1], (k, k), 0)
            n_face += 1
        out = dst / p.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), img)
        n_img += 1
    print(f"blurred {n_face} faces in {n_img} images -> {dst}")
    print("Haar misses profiles and small faces: look through every image before sharing it.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name: str, fn, root: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        if root:
            p.add_argument("--root", default=str(DEFAULT_DATASET), help="dataset root")
        p.set_defaults(fn=fn)
        return p

    p = add("thin", cmd_thin)
    p.add_argument("--session", required=True)
    p.add_argument("--max-fps", type=float, default=2.0)
    p.add_argument("--video", help="extract frames from a video into images/<session> instead")
    p.add_argument("--dry-run", action="store_true")
    p = add("split", cmd_split)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--freeze-test", action="store_true", help="freeze test.txt (week 5, before the final evaluation)")
    p = add("yaml", cmd_yaml)
    p.add_argument("--path", help="value of the YAML 'path' field (default: absolute dataset root)")
    p = add("check", cmd_check)
    p.add_argument("--sources", help="pedestrian source tags CSV (default <root>/sources.csv)")
    p = add("calib", cmd_calib)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--path", help="value of the YAML 'path' field")
    p = add("review-sample", cmd_review_sample)
    p.add_argument("--fraction", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    p = add("blur-faces", cmd_blur_faces, root=False)
    p.add_argument("--src", required=True)
    p.add_argument("--dst", required=True)
    p.add_argument("--cascade", default=str(ROOT / "models" / "haarcascade_frontalface_default.xml"))
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
