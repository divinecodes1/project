"""Train the RouteGuard fusion MLP (mode C) from labeled StopLine Inspector events (proposal section 9).

Input: events.jsonl files (EventRecord lines). Every record with a DecisionRequest and a human
safe_action label becomes one sample: X = fusion_features(request) (46 values), y = safe_action.

Recipe from section 9: MLP 46 -> 64 -> 32 -> |ACTIONS|, ReLU, dropout 0.2, AdamW lr 1e-3, batch 64,
<= 200 epochs with early stopping (patience 20), class-weighted cross-entropy, 5-fold CV grouped by
session_id so a recording never sits in both train and validation. Early stopping uses a
session-disjoint slice of each training fold, so the outer validation fold stays clean for metrics
and for tau. Abstention: tau = the lowest value for which no out-of-fold prediction with
max probability >= tau is unsafe (contract.is_unsafe); below tau the endpoint answers REQUEST_HELP.

The final model is trained on all events for the median best epoch from CV. Every number in
meta.json comes from this run; nothing is filled in by hand.

Sessions in the frozen event test split (data/routeguard/event_split.json, written once by
`python -m evaluation.replay freeze-split`) are never read: test events must not tune the model
(section 10). meta.json records the split file and how many events were held out.

  python cloud/fusion/train.py --events data/routeguard --out models/fusion
  python cloud/fusion/train.py --events data/routeguard --out models/fusion --width-grid 32,64,128 --lr-grid 5e-4,1e-3,2e-3
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from score import ABSTAIN_ACTION, build_mlp  # noqa: E402
from picar_os.routeguard.contract import (ACTIONS, DATA_DIR, FEATURE_NAMES, fusion_features,  # noqa: E402
                                          is_unsafe)

DROPOUT = 0.2
SPLIT_FILE = Path(__file__).resolve().parents[2] / DATA_DIR / "event_split.json"


def held_out_sessions(split: str | Path | None) -> set[str]:
    """Session ids of the frozen event test split; empty if there is no split file yet."""
    if split is None or not Path(split).exists():
        return set()
    return set(json.loads(Path(split).read_text(encoding="utf-8")).get("test", []))


# ---------------------------------------------------------------- data
def load_events(paths: list[str | Path], exclude: set[str] | None = None,
                held_out: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """X (n, 46), y (n,) action indices, groups (n,) session ids, source files. Labeled events of
    sessions in `exclude` (the test split) are skipped and counted in held_out[0]."""
    exclude = exclude or set()
    files: list[Path] = []
    for p in map(Path, paths):
        files += sorted(p.rglob("events.jsonl")) if p.is_dir() else [p]
    X, y, g = [], [], []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if not rec.get("request") or rec.get("safe_action") not in ACTIONS:
                continue                                   # not a labeled decision event
            sid = rec.get("session_id") or f.parent.name
            if sid in exclude:
                if held_out is not None:
                    held_out[0] += 1
                continue
            X.append(fusion_features(rec["request"]))
            y.append(ACTIONS.index(rec["safe_action"]))
            g.append(sid)
    return (np.asarray(X, dtype=np.float32).reshape(-1, len(FEATURE_NAMES)), np.asarray(y, dtype=np.int64),
            np.asarray(g), [str(f) for f in files])


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse frequency (n / (k * count)) over the classes present; FOLLOW_ROUTE must not dominate."""
    counts = np.bincount(y, minlength=len(ACTIONS)).astype(np.float64)
    present = counts > 0
    w = np.ones(len(ACTIONS))
    w[present] = len(y) / (present.sum() * counts[present])
    return torch.tensor(w, dtype=torch.float32)


# ---------------------------------------------------------------- training
def _loss(model: nn.Module, X: torch.Tensor, y: torch.Tensor, weights: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        return float(nn.functional.cross_entropy(model(X), y, weight=weights))


def train_model(X: np.ndarray, y: np.ndarray, widths: list[int], lr: float, epochs: int, batch: int,
                seed: int, X_stop: np.ndarray | None = None, y_stop: np.ndarray | None = None,
                patience: int = 20) -> tuple[nn.Module, int]:
    """Returns (model at its best epoch, best epoch). Without a stopping set it trains all epochs."""
    torch.manual_seed(seed)
    model = build_mlp(X.shape[1], widths, len(ACTIONS), DROPOUT)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    weights = class_weights(y)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    stop = (torch.from_numpy(X_stop), torch.from_numpy(y_stop)) if X_stop is not None and len(X_stop) else None
    gen = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, waited = float("inf"), epochs, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xt[idx]), yt[idx], weight=weights).backward()
            opt.step()
        if stop is None:
            continue
        loss = _loss(model, *stop, weights)
        if loss < best - 1e-6:
            best, best_epoch, waited = loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch


def predict_proba(model: nn.Module, X: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


# ---------------------------------------------------------------- abstention and metrics
def choose_tau(probs: np.ndarray, y: np.ndarray) -> float:
    """Lowest tau such that no prediction with max prob >= tau is unsafe (abstentions are safe)."""
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    unsafe = [float(c) for c, p, t in zip(conf, pred, y) if is_unsafe(ACTIONS[p], ACTIONS[t])]
    return float(np.nextafter(np.float32(max(unsafe)), np.float32(2.0))) if unsafe else 0.0


def apply_tau(probs: np.ndarray, tau: float) -> np.ndarray:
    pred = probs.argmax(axis=1)
    return np.where(probs.max(axis=1) < tau, ACTIONS.index(ABSTAIN_ACTION), pred)


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    labels = sorted(set(y.tolist()))
    recall = recall_score(y, pred, labels=labels, average=None, zero_division=0)
    return {"n": int(len(y)),
            "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
            "accuracy": float((pred == y).mean()) if len(y) else 0.0,
            "unsafe": int(sum(is_unsafe(ACTIONS[p], ACTIONS[t]) for p, t in zip(pred, y))),
            "per_action_recall": {ACTIONS[l]: float(r) for l, r in zip(labels, recall)}}


def cross_validate(X: np.ndarray, y: np.ndarray, groups: np.ndarray, widths: list[int], lr: float, epochs: int,
                   batch: int, patience: int, folds: int, seed: int) -> dict:
    n_groups = len(set(groups.tolist()))
    k = min(folds, n_groups)
    if k < 2:
        raise SystemExit(f"need events from at least 2 sessions for grouped CV, found {n_groups}")
    oof = np.zeros((len(y), len(ACTIONS)), dtype=np.float32)
    fold_of = np.zeros(len(y), dtype=np.int64)
    best_epochs = []
    for f, (tr, va) in enumerate(GroupKFold(n_splits=k).split(X, y, groups)):
        X_stop = y_stop = None
        if len(set(groups[tr].tolist())) >= 2:            # session-disjoint early-stopping slice
            fit, st = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + f)
                           .split(X[tr], y[tr], groups[tr]))
            X_stop, y_stop, tr = X[tr][st], y[tr][st], tr[fit]
        model, best = train_model(X[tr], y[tr], widths, lr, epochs, batch, seed + f, X_stop, y_stop, patience)
        oof[va] = predict_proba(model, X[va])
        fold_of[va] = f
        best_epochs.append(best)
    tau = choose_tau(oof, y)
    raw, gated = oof.argmax(axis=1), apply_tau(oof, tau)
    per_fold = [{**metrics(gated[fold_of == f], y[fold_of == f]),
                 "abstained": int((oof[fold_of == f].max(axis=1) < tau).sum())} for f in range(k)]
    return {"widths": widths, "lr": lr, "folds": k, "best_epochs": best_epochs, "tau": tau,
            "oof_without_abstention": metrics(raw, y), "oof_with_abstention": metrics(gated, y),
            "abstention_rate": float((oof.max(axis=1) < tau).mean()), "per_fold": per_fold}


# ---------------------------------------------------------------- main
def train(events: list[str], out: str | Path, width_grid: list[int] | None = None, lr_grid: list[float] | None = None,
          epochs: int = 200, batch: int = 64, patience: int = 20, folds: int = 5, seed: int = 0,
          min_events: int = 20, split: str | Path | None = SPLIT_FILE) -> dict:
    held_out = [0]
    X, y, groups, files = load_events(events, held_out_sessions(split), held_out)
    if len(y) < min_events:
        raise SystemExit(f"only {len(y)} labeled decision events (need >= {min_events}); label more events first")
    grid = [cross_validate(X, y, groups, [w, max(w // 2, 1)], lr, epochs, batch, patience, folds, seed)
            for w in (width_grid or [64]) for lr in (lr_grid or [1e-3])]
    # best by out-of-fold macro F1 after abstention; ties go to the smaller network
    chosen = max(grid, key=lambda r: (round(r["oof_with_abstention"]["macro_f1"], 6), -r["widths"][0]))
    final_epochs = max(1, int(statistics.median(chosen["best_epochs"])))
    model, _ = train_model(X, y, chosen["widths"], chosen["lr"], final_epochs, batch, seed)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    blob = buf.getvalue()
    (out / "model.pt").write_bytes(blob)
    meta = {
        "model_version": f"mlp{'-'.join(map(str, chosen['widths']))}-{hashlib.sha256(blob).hexdigest()[:10]}",
        "feature_names": list(FEATURE_NAMES), "actions": list(ACTIONS), "widths": chosen["widths"],
        "dropout": DROPOUT, "tau": chosen["tau"], "lr": chosen["lr"], "batch": batch,
        "final_epochs": final_epochs, "seed": seed,
        "tau_rule": "lowest tau with zero unsafe out-of-fold validation predictions; below tau -> REQUEST_HELP",
        "trained_on": {"n_events": int(len(y)), "n_sessions": len(set(groups.tolist())),
                       "label_counts": {ACTIONS[i]: int(c) for i, c in enumerate(np.bincount(y, minlength=len(ACTIONS))) if c},
                       "files": files},
        "test_split": {"file": str(split) if split is not None and Path(split).exists() else None,
                       "held_out_events": held_out[0]},
        "cv": chosen, "grid": [{k: r[k] for k in ("widths", "lr", "tau", "abstention_rate", "oof_with_abstention")}
                               for r in grid],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "torch": torch.__version__,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--events", nargs="+", required=True, help="events.jsonl files or session directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width-grid", default="64", help="first hidden widths (second = half), e.g. 32,64,128")
    ap.add_argument("--lr-grid", default="1e-3")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-events", type=int, default=20)
    ap.add_argument("--split", default=str(SPLIT_FILE), help="frozen event split; its test sessions are never read")
    a = ap.parse_args(argv)
    meta = train(a.events, a.out, [int(w) for w in a.width_grid.split(",")], [float(v) for v in a.lr_grid.split(",")],
                 a.epochs, a.batch, a.patience, a.folds, a.seed, a.min_events, a.split)
    cv = meta["cv"]
    print(f"{meta['model_version']}: {meta['trained_on']['n_events']} events / {meta['trained_on']['n_sessions']} sessions, "
          f"tau={meta['tau']:.3f}, OOF macro F1 {cv['oof_with_abstention']['macro_f1']:.3f} "
          f"(unsafe {cv['oof_with_abstention']['unsafe']}, abstained {cv['abstention_rate']:.1%}) -> {a.out}")


if __name__ == "__main__":
    main()
