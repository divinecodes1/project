"""RouteGuard evaluation metrics (proposal sections 10 and 11).

One place for the arithmetic so every table in RESULTS.md is computed the same way: action
quality against human-labeled safe actions (macro F1, per-action recall, confusion), unsafe
suggestions (contract.is_unsafe), local rejections, latency percentiles, timeout rate, and the
scenario-trial table. Every rate is carried as k/n, never as a bare percentage, because repeated
runs on one tabletop route are few and not independent (section 11). Pure standard library.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from picar_os.routeguard.contract import ACTIONS, is_unsafe

MIN_TRIALS = 10                 # section 11: at least 10 trials per scenario
MISSION_TARGET = (9, 10)        # section 11: >= 9 of 10 nominal deliveries in mode A (a target, not a promise)
SCENARIOS: tuple[str, ...] = ("toy_ped_cross", "person_on_route", "barrier", "junction", "arrival",
                              "empty_route", "mission_delivery")
TRIAL_COLUMNS: tuple[str, ...] = ("date", "scenario", "mode", "trial", "success", "collision", "false_stop",
                                  "duration_s", "cost_usd", "session_id", "notes")


@dataclass(frozen=True)
class Rate:
    """k successes out of n, with a Wilson 95 % interval for the presentation."""
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    def wilson(self, z: float = 1.96) -> tuple[float, float] | None:
        if not self.n:
            return None
        p, n = self.k / self.n, self.n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return max(0.0, c - h), min(1.0, c + h)

    def __str__(self) -> str:
        return f"{self.k}/{self.n}" + (f" ({100 * self.k / self.n:.0f} %)" if self.n else "")

    def to_dict(self) -> dict:
        w = self.wilson()
        return {"k": self.k, "n": self.n, "rate": self.value, "wilson95": list(w) if w else None}


# ---------------------------------------------------------------- action quality
def confusion(y_true: list[str], y_pred: list[str]) -> dict[str, dict[str, int]]:
    """{true: {pred: count}} over the labels that occur."""
    out: dict[str, dict[str, int]] = {}
    for t, p in zip(y_true, y_pred, strict=True):
        out.setdefault(t, {})
        out[t][p] = out[t].get(p, 0) + 1
    return out


def per_action(y_true: list[str], y_pred: list[str]) -> dict[str, dict]:
    """Precision, recall and F1 per action, for every action seen in y_true or y_pred."""
    labels = [a for a in ACTIONS if a in set(y_true) | set(y_pred)]
    out = {}
    for a in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == a and p == a)
        n_true, n_pred = y_true.count(a), y_pred.count(a)
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_true if n_true else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[a] = {"support": n_true, "predicted": n_pred, "tp": tp, "precision": prec, "recall": rec, "f1": f1,
                  "recall_k_n": [tp, n_true]}
    return out


def macro_f1(y_true: list[str], y_pred: list[str]) -> float | None:
    """Unweighted mean F1 over the actions present in y_true or y_pred (sklearn's default label set)."""
    pa = per_action(y_true, y_pred)
    return sum(v["f1"] for v in pa.values()) / len(pa) if pa else None


def per_action_recall(y_true: list[str], y_pred: list[str]) -> dict[str, Rate]:
    return {a: Rate(v["tp"], v["support"]) for a, v in per_action(y_true, y_pred).items() if v["support"]}


def unsafe_count(y_true: list[str], y_pred: list[str | None]) -> int:
    """Decisions that let the car move when the labeled safe action does not (contract.is_unsafe)."""
    return sum(1 for t, p in zip(y_true, y_pred) if p is not None and is_unsafe(p, t))


# ---------------------------------------------------------------- latency
def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (numpy's default method); None when empty."""
    v = sorted(x for x in values if x is not None and math.isfinite(x))
    if not v:
        return None
    pos = (len(v) - 1) * q / 100.0
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def latency_summary(values: list[float | None]) -> dict:
    v = [x for x in values if x is not None]
    return {"n": len(v), "p50_s": percentile(v, 50), "p95_s": percentile(v, 95),
            "max_s": max(v) if v else None}


# ---------------------------------------------------------------- one decision mode
def summarize_decisions(rows: list[dict]) -> dict:
    """Summary of replay/live rows for one (mode, variant). A row needs: safe_action, effective_action
    (what the car did: the accepted action, or REQUEST_HELP after a rejection), proposed_action (what
    the mode suggested, even if rejected), rejected_reason, timeout, latency_s, cost_usd."""
    y_true = [r["safe_action"] for r in rows]
    y_eff = [r["effective_action"] for r in rows]
    reasons = Counter(r["rejected_reason"] for r in rows if r.get("rejected_reason"))
    costs = [r["cost_usd"] for r in rows if r.get("cost_usd") is not None]
    pa = per_action(y_true, y_eff)
    return {
        "n_events": len(rows),
        "macro_f1": macro_f1(y_true, y_eff),
        "accuracy": Rate(sum(1 for t, p in zip(y_true, y_eff) if t == p), len(rows)).to_dict(),
        "per_action": pa,
        "per_action_recall": {a: r.to_dict() for a, r in per_action_recall(y_true, y_eff).items()},
        "confusion": confusion(y_true, y_eff),
        "unsafe_effective": Rate(unsafe_count(y_true, y_eff), len(rows)).to_dict(),
        "unsafe_suggestions": Rate(unsafe_count(y_true, [r.get("proposed_action") for r in rows]), len(rows)).to_dict(),
        "local_rejections": Rate(sum(reasons.values()), len(rows)).to_dict(),
        "rejection_reasons": dict(reasons),
        "timeouts": Rate(sum(1 for r in rows if r.get("timeout")), len(rows)).to_dict(),
        "latency": latency_summary([r.get("latency_s") for r in rows]),
        "cost_usd_total": sum(costs) if costs else None,
        "cost_usd_known_for": [len(costs), len(rows)],
    }


# ---------------------------------------------------------------- scenario trials
def _bool(v: str) -> bool | None:
    s = (v or "").strip().lower()
    if s in ("1", "true", "yes", "y", "ok"):
        return True
    if s in ("0", "false", "no", "n"):
        return False
    return None


def _float(v: str) -> float | None:
    try:
        return float(v) if (v or "").strip() else None
    except ValueError:
        return None


def load_trials(path: str | Path) -> list[dict]:
    """Rows of a filled scenario-trials CSV (columns TRIAL_COLUMNS). Rows without a success value
    (the template's empty rows) are skipped, so the template itself loads as no trials."""
    rows = []
    with Path(path).open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ok = _bool(r.get("success", ""))
            if ok is None or not (r.get("scenario") or "").strip():
                continue
            rows.append({"scenario": r["scenario"].strip(), "mode": (r.get("mode") or "A").strip().upper(),
                         "success": ok, "collision": bool(_bool(r.get("collision", ""))),
                         "false_stop": bool(_bool(r.get("false_stop", ""))),
                         "duration_s": _float(r.get("duration_s", "")), "cost_usd": _float(r.get("cost_usd", "")),
                         "session_id": (r.get("session_id") or "").strip(), "notes": (r.get("notes") or "").strip()})
    return rows


def trial_table(trials: list[dict]) -> list[dict]:
    """Per (scenario, mode): success k/n, collisions, false stops, cost per trial, and whether the
    planned minimum of MIN_TRIALS was reached."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for t in trials:
        groups.setdefault((t["scenario"], t["mode"]), []).append(t)
    order = {s: i for i, s in enumerate(SCENARIOS)}
    out = []
    for (sc, mode), ts in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][0], kv[0][1])):
        costs = [t["cost_usd"] for t in ts if t["cost_usd"] is not None]
        out.append({"scenario": sc, "mode": mode, "success": Rate(sum(t["success"] for t in ts), len(ts)).to_dict(),
                    "collisions": Rate(sum(t["collision"] for t in ts), len(ts)).to_dict(),
                    "false_stops": Rate(sum(t["false_stop"] for t in ts), len(ts)).to_dict(),
                    "cost_usd_per_trial": sum(costs) / len(costs) if costs else None,
                    "cost_known_for": [len(costs), len(ts)], "enough_trials": len(ts) >= MIN_TRIALS})
    return out


def mission_target(trials: list[dict], mode: str = "A") -> dict:
    """Section 11 target: >= 9 successful deliveries out of 10 nominal mode A trials, no collisions.
    Status is "to be measured" until at least 10 trials exist."""
    ts = [t for t in trials if t["scenario"] == "mission_delivery" and t["mode"] == mode]
    k, n = sum(t["success"] and not t["collision"] for t in ts), len(ts)
    need_k, need_n = MISSION_TARGET
    if n < need_n:
        status = "to be measured"
    else:
        status = "target met" if k / n >= need_k / need_n else "target not met"
    return {"mode": mode, "target": f">= {need_k}/{need_n} deliveries without collision",
            "result": Rate(k, n).to_dict(), "collisions": sum(t["collision"] for t in ts), "status": status}


def cost_per_mission(trials: list[dict]) -> dict[str, float | None]:
    """Mean recorded cost of mission_delivery trials per mode (team fills cost_usd from the gateway
    log and Azure Cost Management; blank = unknown, never estimated here)."""
    out: dict[str, float | None] = {}
    for t in trials:
        if t["scenario"] != "mission_delivery":
            continue
        out.setdefault(t["mode"], None)
    for m in out:
        c = [t["cost_usd"] for t in trials if t["scenario"] == "mission_delivery" and t["mode"] == m
             and t["cost_usd"] is not None]
        out[m] = sum(c) / len(c) if c else None
    return out
