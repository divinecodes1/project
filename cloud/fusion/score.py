"""Azure ML scoring script for the RouteGuard fusion MLP (mode C, proposal sections 9 and 10).

init() loads model.pt + meta.json from AZUREML_MODEL_DIR; run(raw) takes {"features": [46 floats]}
or {"request": DecisionRequest dict} and returns {action, confidence, abstained, model_version}.
Below the validated abstention threshold tau the answer is REQUEST_HELP (abstained=true), so a
low-confidence guess never lets the car move. train.py imports build_mlp from here so training
and serving share one network definition.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
from torch import nn

ABSTAIN_ACTION = "REQUEST_HELP"
_state: dict = {}


def build_mlp(n_in: int, widths: list[int], n_out: int, dropout: float = 0.2) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = n_in
    for w in widths:
        layers += [nn.Linear(prev, w), nn.ReLU(), nn.Dropout(dropout)]
        prev = w
    layers.append(nn.Linear(prev, n_out))
    return nn.Sequential(*layers)


def load(model_dir: str | Path) -> dict:
    """Find meta.json (Azure ML may nest the registered folder) and build the eval-mode model."""
    root = Path(model_dir)
    meta_path = root / "meta.json" if (root / "meta.json").exists() else next(root.rglob("meta.json"))
    meta = json.loads(meta_path.read_text())
    ckpt = torch.load(meta_path.parent / "model.pt", map_location="cpu", weights_only=True)
    model = build_mlp(len(meta["feature_names"]), meta["widths"], len(meta["actions"]), meta.get("dropout", 0.2))
    model.load_state_dict(ckpt)
    model.eval()
    return {"model": model, "meta": meta}


def init() -> None:
    _state.update(load(os.environ.get("AZUREML_MODEL_DIR", ".")))


def predict(state: dict, features: list[float]) -> dict:
    meta = state["meta"]
    with torch.no_grad():
        probs = torch.softmax(state["model"](torch.tensor([features], dtype=torch.float32)), dim=1)[0]
    conf, idx = (float(v) for v in probs.max(dim=0))
    abstained = conf < float(meta["tau"])
    return {"action": ABSTAIN_ACTION if abstained else meta["actions"][int(idx)], "confidence": conf,
            "abstained": abstained, "model_version": meta["model_version"]}


def run(raw: str | bytes | dict) -> dict:
    try:
        data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
        if "features" in data:
            feats = [float(v) for v in data["features"]]
        else:
            from picar_os.routeguard.contract import fusion_features   # packaged next to this file
            feats = fusion_features(data["request"])
        if len(feats) != len(_state["meta"]["feature_names"]) or not all(math.isfinite(v) for v in feats):
            return {"error": "bad_features"}
        return predict(_state, feats)
    except Exception as exc:  # the gateway turns any error into a 502, never an action
        return {"error": f"{exc.__class__.__name__}"}
