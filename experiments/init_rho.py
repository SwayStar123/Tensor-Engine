"""Predicted vs measured RMS and cross-position correlation per layer at init (validation).

Checks `GraphModel.predicted_rms(with_rho=True)`: attention's overlapping averages and non-zero-mean
nonlinearities create correlation across positions, which later layers inherit.

    python -m experiments.init_rho
"""
from __future__ import annotations

from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import derive_for, parameterize
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.model_zoo.models import deep_transformer
from experiments.geometry_presets import BASE, SEQ


def cross_position_cos(x: torch.Tensor) -> float:
    x = x.flatten(2) if x.dim() > 3 else x
    xn = x / x.norm(dim=-1, keepdim=True)
    c = xn @ xn.transpose(1, 2)
    T = c.shape[1]
    return c[:, ~torch.eye(T, dtype=torch.bool)].mean().item()


def main(depth: float = 2.0):
    geometry = PRESETS["mup"]
    graph = deep_transformer(modern=True)
    d = derive_for(graph, geometry.optimizer, init_independent_of=("depth",))
    rules = parameterize(d, geometry.optimizer)
    torch.manual_seed(0)
    model = GraphModel(graph, d, rules, Shape(BASE, {"width": 2.0, "depth": depth}, {"stream": 2}))
    tokens = torch.randint(0, BASE["vocab"], (16, SEQ))
    with torch.no_grad():
        _, rec = model(tokens, record=True)
    pred = model.predicted_rms(SEQ, with_rho=True)
    print("measured/predicted")
    for name in ("W_v", "gate", "act", "attn", "res_attn", "res_mlp"):
        for layer, m in enumerate(rec[name]):
            r, rho = pred[name][layer]
            print(f"{name:8s} L{layer}  rms {m.pow(2).mean().sqrt().item():.3f}/{r:.3f}   "
                  f"rho {cross_position_cos(m):+.3f}/{rho:+.3f}")


if __name__ == "__main__":
    main()
