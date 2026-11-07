"""Predicted vs measured RMS of every tensor at init (validates `constants.py` and the RMS pass).

Predictions come from the rules plus `constants.py` (Gaussian pre-activations, independent product
inputs, i.i.d. scores, independent values). Random tokens satisfy the value-independence assumption;
real text (repeated bytes) does not, which shows up in attention's output.

    python -m experiments.init_rms
"""
from __future__ import annotations

import numpy as np
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.model_zoo.models import deep_transformer
from experiments.geometry_presets import BASE, BASE_DEPTH, SEQ, data, batch

SHOW = ["embed", "ln_attn", "W_q", "q_norm", "scores", "attn", "W_o", "res_attn", "ln_mlp", "W_gate", "gate",
        "W_up", "act", "W_down", "res_mlp", "ln_f", "unembed"]


def compare(preset: str, width: float, text: bool):
    geometry = PRESETS[preset]
    graph = deep_transformer(stream=geometry.stream, modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer, geometry.gauge)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": width, "depth": 1.0}, BASE_DEPTH),
                       unit=geometry.unit, seq_len=SEQ if geometry.unit else None)
    if text:
        tokens = batch(data(), np.random.default_rng(0), False)[0].cpu()
    else:
        tokens = torch.randint(0, BASE["vocab"], (16, SEQ))
    with torch.no_grad():
        _, rec = model(tokens, record=True)
    predicted = model.predicted_rms(SEQ)
    rows = []
    for name in SHOW:
        if name in rec and name in predicted:
            measured = np.mean([t.pow(2).mean().sqrt().item() for t in rec[name]])
            rows.append(f"{name}:{measured:.3f}/{np.mean(predicted[name]):.3f}")
    return rows


def main():
    for preset in ("mup", "unit"):
        for text in (False, True):
            print(f"{preset:5s} {'text  ' if text else 'random'}  measured/predicted  " + "  ".join(compare(preset, 2.0, text)))


if __name__ == "__main__":
    main()
