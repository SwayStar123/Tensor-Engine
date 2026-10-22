"""Score RMS for the shipped half-depth normalised transformer and its unit-gain alternative.

    python -m experiments.half_depth_scores
"""
from __future__ import annotations

import numpy as np
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, _objective

BASE = {"vocab": 128, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 64}
DEPTHS = (4, 16, 64)


def score_rms(graph, derivation, rules, depth: int, seed: int, steps: int = 2,
              lr: float = 0.01) -> tuple[float, float]:
    torch.manual_seed(seed)
    shape = Shape(BASE, {"width": 1.0, "depth": float(depth)}, {"stream": 1})
    model = GraphModel(graph, derivation, rules, shape).double()
    inputs = _inputs(graph, shape, 1, 4)
    inputs = {name: value.double() if value.is_floating_point() else value for name, value in inputs.items()}
    targets = torch.randint(0, BASE["vocab"], (1, 4))
    optimizer = EngineOptimizer(param_groups(model, lr, BASE_EPS, optimizer=ADAM))
    readings = []
    for step in range(steps + 1):
        optimizer.zero_grad()
        logits, record = model(None, record=True, inputs=inputs)
        readings.append(torch.cat([value.flatten() for value in record["scores"]]).square().mean().sqrt().item())
        if step < steps:
            sum(_objective(t, y, targets, 1) for t, y in zip(graph.loss_inputs, logits)).backward()
            optimizer.step()
    return readings[0], readings[-1]


def main() -> None:
    torch.set_num_threads(1)
    graph = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
    derivations = {
        "derived": derive_for(graph, ADAM),
        "unit gains": derive_for(graph, ADAM, init={"q_norm": Mono.of(), "k_norm": Mono.of()}),
    }
    for depth in DEPTHS:
        for label, derivation in derivations.items():
            rules = parameterize(derivation, ADAM)
            values = [score_rms(graph, derivation, rules, depth, seed) for seed in range(3)]
            mean = np.mean(values, axis=0)
            print(f"L={depth:2d} {label:10s} score RMS init/final {mean[0]:.3f}/{mean[1]:.3f}")


if __name__ == "__main__":
    main()
