"""Q5: compare decision modes A, B and C on identical frozen event packets (section 10).

Loads decision EventRecords that carry a frozen DecisionRequest and a human-labeled safe_action
from data/routeguard/<session>/events.jsonl and sends each request, unchanged, through:
  A  rules.decide_local, in process;
  B  the gateway (Azure OpenAI deployment), and
  C  the gateway (fusion endpoint), both through the car's own GatewayClient.
Every reply goes through the car's ResponseValidator with the 3 s deadline. A failed or rejected
reply counts as what the car would do, REQUEST_HELP; there is no fallback to another mode, so each
failure stays attributable. Ablations (section 10): drop images (B), drop sensor fields
(ultrasonic, grayscale, line state), and replace the fusion model with rules (C -> rules on the
request as mode C sees it). The recorded live decision of each event is summarised too ("live").

Leakage: the event test split (data/routeguard/event_split.json, frozen once by `freeze-split`) is
reported separately and must never be used to tune prompts, thresholds or the fusion model; use
`tuning_packets()` in any tuning script. Replay itself tunes nothing.

    python -m evaluation.replay freeze-split --fraction 0.3
    python -m evaluation.replay run --modes A                         # offline
    ROUTEGUARD_GATEWAY_URL=https://... ROUTEGUARD_DEVICE_TOKEN=... \
        python -m evaluation.replay run --modes A B C --ablations full no_images no_sensors rules_for_fusion
Writes results/replay.json (rows + summaries) and results/replay.md.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import random
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from picar_os.routeguard.contract import (ACTIONS, DATA_DIR, Action, DecisionClient, DecisionRequest,  # noqa: E402
                                          EventRecord, ResponseValidator)
from picar_os.routeguard.inspector import load_events  # noqa: E402
from picar_os.routeguard.rules import decide_local  # noqa: E402

from evaluation.metrics import summarize_decisions  # noqa: E402

DEADLINE_S = 3.0
SPLIT_FILE = ROOT / DATA_DIR / "event_split.json"
ABLATIONS = ("full", "no_images", "no_sensors", "rules_for_fusion")
GATEWAY_URL_ENV = "ROUTEGUARD_GATEWAY_URL"


@dataclass
class Packet:
    session_id: str
    record: EventRecord
    request: DecisionRequest
    safe_action: str
    scenario: str | None
    split: str = "dev"           # "dev" or "test"


# ---------------------------------------------------------------- split (never tune on test)
def load_test_sessions(path: str | Path = SPLIT_FILE) -> set[str]:
    p = Path(path)
    return set(json.loads(p.read_text(encoding="utf-8")).get("test", [])) if p.exists() else set()


def freeze_split(sessions: list[str], path: str | Path = SPLIT_FILE, fraction: float = 0.3, seed: int = 0) -> dict:
    """Pick test sessions once and write them; refuses to change an existing split."""
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"{p} exists; the event test split is frozen and must not change")
    pool = sorted(set(sessions))
    k = max(1, round(fraction * len(pool))) if pool else 0
    test = sorted(random.Random(seed).sample(pool, k))
    d = {"test": test, "dev": [s for s in pool if s not in test], "seed": seed, "fraction": fraction,
         "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return d


def tuning_packets(packets: list[Packet]) -> list[Packet]:
    """The only packets a prompt, threshold or model may be tuned on."""
    return [p for p in packets if p.split != "test"]


# ---------------------------------------------------------------- packets
def session_dirs(base: str | Path) -> list[Path]:
    b = Path(base)
    if (b / "events.jsonl").exists():
        return [b]
    return sorted(d for d in b.iterdir() if d.is_dir() and (d / "events.jsonl").exists()) if b.exists() else []


def load_packets(bases: list[str | Path], test_sessions: set[str] | None = None) -> tuple[list[Packet], dict]:
    """Labeled decision packets; returns (packets, skip counts) so unlabeled events are visible."""
    test_sessions = test_sessions or set()
    out, skipped = [], {"no_request": 0, "unlabeled": 0, "bad_label": 0}
    for d in [d for b in bases for d in session_dirs(b)]:
        for rec in load_events(d / "events.jsonl"):
            if not rec.request:
                skipped["no_request"] += 1
                continue
            if not rec.safe_action:
                skipped["unlabeled"] += 1
                continue
            if rec.safe_action not in ACTIONS:
                skipped["bad_label"] += 1
                continue
            sid = rec.session_id or d.name
            out.append(Packet(sid, rec, DecisionRequest.from_dict(rec.request), rec.safe_action, rec.scenario,
                              "test" if sid in test_sessions else "dev"))
    return out, skipped


def attach_image(p: Packet, session_dir: Path) -> DecisionRequest:
    """Mode B: add the event's logged JPEG when the frozen request has none and no pedestrian is
    tracked (privacy, section 14). Off by default: it changes the frozen packet."""
    req = p.request
    tracks = list(req.tracks) + [t for side in (req.scan or {}).values() for t in side]
    if req.images or not p.record.image_path or any(t.get("label") == "pedestrian" for t in tracks):
        return req
    f = session_dir / p.record.image_path
    return replace(req, images=[base64.b64encode(f.read_bytes()).decode("ascii")]) if f.exists() else req


def ablate(req: DecisionRequest, ablation: str) -> DecisionRequest:
    """The request a mode sees under one ablation. Sensor fields keep their schema (the gateway
    requires them) but carry no information: sonar invalid, grayscale zeros, line unknown."""
    if ablation == "no_images":
        return replace(req, images=[])
    if ablation == "no_sensors":
        return replace(req, ultrasonic_cm=None, ultrasonic_valid=False, grayscale=[0, 0, 0], line_state="unknown",
                       images=list(req.images))
    return replace(req, images=list(req.images))


# ---------------------------------------------------------------- one call
def call_local(req: DecisionRequest) -> tuple[dict, float, float]:
    t0 = time.monotonic()
    raw = decide_local(req).to_dict()
    return raw, t0, time.monotonic()


def call_client(client: DecisionClient, req: DecisionRequest, deadline_s: float = DEADLINE_S,
                clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                grace_s: float = 0.5) -> tuple[dict, float, float]:
    """Submit and poll like the mission does; gives up (client cancelled) shortly after the deadline."""
    t0 = clock()
    client.submit(req, t0)
    while True:
        raw, t = client.poll()
        if raw is not None:
            return raw, t0, t if t is not None else clock()
        now = clock()
        if now - t0 > deadline_s + grace_s:
            client.cancel()
            return {"error": "timeout"}, t0, now
        sleep(0.01)


def judge(p: Packet, mode: str, variant: str, req: DecisionRequest, raw: dict, sent: float, received: float,
          deadline_s: float = DEADLINE_S) -> dict:
    """One result row, judged by the car's ResponseValidator. Rejected -> the car does REQUEST_HELP."""
    resp, why = ResponseValidator(req.mission_epoch, deadline_s).check(raw, req, sent, received)
    err = raw.get("error") if isinstance(raw, dict) else None
    proposed = raw.get("action") if isinstance(raw, dict) and raw.get("action") in ACTIONS else None
    reason = None if resp else (f"error:{err}" if err else why)
    return {"session_id": p.session_id, "split": p.split, "scenario": p.scenario, "event_type": req.event_type,
            "original_request_id": p.record.request["request_id"], "request_id": req.request_id,
            "mode": mode, "variant": variant, "safe_action": p.safe_action,
            "proposed_action": proposed, "action": resp.action if resp else None,
            "effective_action": resp.action if resp else Action.REQUEST_HELP.value,
            "rejected_reason": reason, "timeout": err == "timeout" or why == "late",
            "latency_s": received - sent, "model_version": resp.model_version if resp else None,
            "reason_code": resp.reason_code if resp else None,
            "cost_usd": raw.get("cost_usd") if isinstance(raw, dict) else None,
            "tokens_in": raw.get("tokens_in") if isinstance(raw, dict) else None,
            "tokens_out": raw.get("tokens_out") if isinstance(raw, dict) else None}


def live_row(p: Packet) -> dict:
    """What actually happened on the car when the event was recorded."""
    r = p.record
    proposed = (r.response or {}).get("action")
    return {"session_id": p.session_id, "split": p.split, "scenario": p.scenario, "event_type": p.request.event_type,
            "original_request_id": p.request.request_id, "request_id": p.request.request_id,
            "mode": r.mode, "variant": "live", "safe_action": p.safe_action,
            "proposed_action": proposed if proposed in ACTIONS else None,
            "action": proposed if r.response and not r.rejected_reason else None,
            "effective_action": r.action_taken or Action.REQUEST_HELP.value,
            "rejected_reason": r.rejected_reason, "timeout": r.rejected_reason in ("late", "error:timeout", "timeout"),
            "latency_s": r.latency_s, "model_version": r.decision_model_version or None,
            "reason_code": (r.response or {}).get("reason_code"), "cost_usd": None, "tokens_in": None, "tokens_out": None}


# ---------------------------------------------------------------- run
def replay(packets: list[Packet], modes: list[str], ablations: list[str] = ("full",),
           clients: dict[str, DecisionClient] | None = None, deadline_s: float = DEADLINE_S,
           image_dirs: dict[str, Path] | None = None, include_live: bool = True) -> list[dict]:
    """All rows for the chosen modes and ablations. B/C need a client each; a missing client is an
    error, never a silent switch to another mode."""
    clients = clients or {}
    for m in modes:
        if m not in ("A", "B", "C"):
            raise ValueError(f"unknown mode {m!r}")
        if m in ("B", "C") and m not in clients:
            raise ValueError(f"mode {m} needs a gateway client (set {GATEWAY_URL_ENV}); no fallback to another mode")
    rows = []
    for p in packets:
        if include_live:
            rows.append(live_row(p))
        for m in modes:
            for ab in ablations:
                if ab == "no_images" and m != "B":
                    continue                     # A and C never use images
                if ab == "rules_for_fusion" and m != "C":
                    continue
                base = p.request
                if m == "B" and image_dirs and p.session_id in image_dirs:
                    base = attach_image(p, image_dirs[p.session_id])
                req = replace(ablate(base, ab if ab != "rules_for_fusion" else "full"),
                              mode=m, request_id=DecisionRequest.new_id())
                if m == "A" or ab == "rules_for_fusion":
                    raw, t0, t1 = call_local(replace(req, images=[]))
                else:
                    raw, t0, t1 = call_client(clients[m], req, deadline_s)
                rows.append(judge(p, m, ab, req, raw, t0, t1, deadline_s))
    return rows


def attach_costs(rows: list[dict], gateway_log: str | Path) -> int:
    """Join cost_usd and token counts from the gateway's JSON log lines by request_id."""
    by_id = {}
    for line in Path(gateway_log).read_text(encoding="utf-8", errors="replace").splitlines():
        i = line.find("{")
        if i < 0:
            continue
        try:
            d = json.loads(line[i:])
        except ValueError:
            continue
        if isinstance(d, dict) and d.get("request_id"):
            by_id[d["request_id"]] = d
    n = 0
    for r in rows:
        d = by_id.get(r["request_id"])
        if d:
            r["cost_usd"], r["tokens_in"], r["tokens_out"] = d.get("cost_usd"), d.get("tokens_in"), d.get("tokens_out")
            n += 1
    return n


def summarize(rows: list[dict]) -> dict:
    """{split: {"mode/variant": summary}}; dev and test are never pooled."""
    out: dict[str, dict] = {}
    for split in sorted({r["split"] for r in rows}):
        keys = sorted({(r["mode"], r["variant"]) for r in rows if r["split"] == split})
        out[split] = {f"{m}/{v}": summarize_decisions([r for r in rows if r["split"] == split
                                                       and r["mode"] == m and r["variant"] == v]) for m, v in keys}
    return out


def _f(v, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _kn(d: dict) -> str:
    return f"{d['k']}/{d['n']}"


def markdown(res: dict) -> str:
    lines = ["# Q5: decision modes on frozen event packets", "",
             f"Packets: {res['n_packets']} labeled ({res['skipped']}). Deadline {res['deadline_s']} s. "
             f"Logged images attached to mode B: {'yes' if res.get('attach_images') else 'no'}. "
             "Rejected or failed replies count as REQUEST_HELP (no fallback).", ""]
    for split, summ in res["summary"].items():
        lines += [f"## Split: {split}" + (" (held out; never used for tuning)" if split == "test" else ""), "",
                  "| mode/variant | n | macro F1 | accuracy | unsafe (effective) | unsafe suggestions | "
                  "rejections | timeouts | p50 s | p95 s | cost USD |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, s in summ.items():
            cost = "n/a" if s["cost_usd_total"] is None else f"{s['cost_usd_total']:.4f} ({s['cost_usd_known_for'][0]}/{s['cost_usd_known_for'][1]} known)"
            lines.append(f"| {k} | {s['n_events']} | {_f(s['macro_f1'])} | {_kn(s['accuracy'])} | {_kn(s['unsafe_effective'])} | "
                         f"{_kn(s['unsafe_suggestions'])} | {_kn(s['local_rejections'])} | {_kn(s['timeouts'])} | "
                         f"{_f(s['latency']['p50_s'])} | {_f(s['latency']['p95_s'])} | {cost} |")
        lines += ["", "Per-action recall (k/n):", "",
                  "| mode/variant | " + " | ".join(ACTIONS) + " |", "|---|" + "---|" * len(ACTIONS)]
        for k, s in summ.items():
            rec = s["per_action_recall"]
            lines.append(f"| {k} | " + " | ".join(_kn(rec[a]) if a in rec else "-" for a in ACTIONS) + " |")
        lines.append("")
    return "\n".join(lines) + "\n"


def cmd_run(a: argparse.Namespace) -> int:
    test = load_test_sessions(a.split)
    if not Path(a.split).exists():
        print(f"warning: no event split at {a.split}; every packet counts as dev. Freeze one before tuning.")
    packets, skipped = load_packets(a.sessions, test)
    if not packets:
        print(f"error: no labeled decision events found (skipped: {skipped})", file=sys.stderr)
        return 2
    clients: dict[str, DecisionClient] = {}
    if set(a.modes) & {"B", "C"}:
        url = a.gateway_url or os.environ.get(GATEWAY_URL_ENV)
        if not url:
            print(f"error: modes B/C need --gateway-url or {GATEWAY_URL_ENV}", file=sys.stderr)
            return 2
        from picar_os.routeguard.cloud_client import TOKEN_ENV, GatewayClient
        token = os.environ.get(TOKEN_ENV)                # never on the command line
        clients = {m: GatewayClient(m, url, a.deadline, token=token) for m in a.modes if m in ("B", "C")}
    image_dirs = None
    if a.attach_images:
        image_dirs = {d.name: d for b in a.sessions for d in session_dirs(b)}
    rows = replay(packets, a.modes, a.ablations, clients, a.deadline, image_dirs)
    joined = attach_costs(rows, a.gateway_log) if a.gateway_log else 0
    res = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "modes": a.modes, "ablations": a.ablations,
           "deadline_s": a.deadline, "attach_images": a.attach_images, "n_packets": len(packets), "skipped": skipped,
           "split_file": str(a.split) if Path(a.split).exists() else None, "costs_joined": joined,
           "summary": summarize(rows), "rows": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = markdown(res)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out} and {out.with_suffix('.md')}")
    return 0


def cmd_freeze(a: argparse.Namespace) -> int:
    sessions = [d.name for b in a.sessions for d in session_dirs(b)]
    try:
        d = freeze_split(sessions, a.split, a.fraction, a.seed)
    except FileExistsError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"froze event split: {len(d['test'])} test, {len(d['dev'])} dev sessions -> {a.split}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "freeze-split"):
        s = sub.add_parser(name)
        s.add_argument("--sessions", nargs="+", default=[str(ROOT / DATA_DIR)])
        s.add_argument("--split", default=str(SPLIT_FILE))
    r = sub.choices["run"]
    r.add_argument("--modes", nargs="+", default=["A"], choices=["A", "B", "C"])
    r.add_argument("--ablations", nargs="+", default=["full"], choices=list(ABLATIONS))
    r.add_argument("--gateway-url", help=f"default ${GATEWAY_URL_ENV}; token from $ROUTEGUARD_DEVICE_TOKEN")
    r.add_argument("--deadline", type=float, default=DEADLINE_S)
    r.add_argument("--attach-images", action="store_true", help="mode B: add the logged JPEG when no pedestrian")
    r.add_argument("--gateway-log", help="gateway JSON log to join cost_usd/tokens by request_id")
    r.add_argument("--out", default=str(ROOT / "results" / "replay.json"))
    f = sub.choices["freeze-split"]
    f.add_argument("--fraction", type=float, default=0.3)
    f.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_freeze(a)


if __name__ == "__main__":
    sys.exit(main())
