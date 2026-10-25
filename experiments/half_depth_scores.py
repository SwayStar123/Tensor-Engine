"""Half-depth normalised attention: score scale, softmax degeneracy and branch movement for derived and unit Q/K gains.

Per step (init, then after each Adam step): score RMS, max |probs - uniform| over the mask's support, max |probs -
probs at init|, the relative RMS change of the attention branch, and max |g_q g_k| (the input-independent bound on
the scores through norm-then-gain). Null: the same deviation statistic for softmax(c Z), Z iid N(0, 1) on the same
mask, at c = the measured score RMS (what a linearised softmax predicts) and at c = 1 (nondegenerate control)."""
from __future__ import annotations

import numpy as np
import torch

from tensor_engine import ADAM, Mono, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _inputs, _objective

BASE = {"vocab": 128, "d_model": 64, "heads": 4, "head_dim": 16, "d_ff": 64}
DEPTHS = (4, 16, 64, 256)
SEEDS = (0, 1, 2)
STEPS = 3
T = 8


KEYS = -2   # probs are (..., query, key, head)


def deviation(probs: torch.Tensor) -> float:
    support = probs > 0
    uniform = support / support.sum(KEYS, keepdim=True)
    return (probs - uniform).abs().max().item()


def null_deviation(probs: torch.Tensor, scale: float) -> float:
    scores = scale * torch.randn_like(probs)
    return deviation(scores.masked_fill(probs == 0, -torch.inf).softmax(KEYS))


def gain_product(model) -> float:
    gains = dict(model.named_parameters())
    return max((gains[q] * gains[q.replace("q_norm", "k_norm")]).abs().max().item() for q in gains if "q_norm" in q)


def relative_change(x: torch.Tensor, x0: torch.Tensor) -> float:
    dims = tuple(range(1, x.dim()))
    return ((x - x0).square().mean(dims).sqrt() / x0.square().mean(dims).sqrt()).mean().item()


def run(graph, derivation, rules, depth: int, seed: int, lr: float = 0.01) -> np.ndarray:
    """Rows per step: score RMS, deviation, probs change, branch change, gain product, null at score RMS, null at 1."""
    torch.manual_seed(seed)
    shape = Shape(BASE, {"width": 1.0, "depth": float(depth)}, {"stream": 1})
    model = GraphModel(graph, derivation, rules, shape).double()
    inputs = {k: v.double() if v.is_floating_point() else v for k, v in _inputs(graph, shape, 1, T).items()}
    targets = torch.randint(0, BASE["vocab"], (1, T))
    optimizer = EngineOptimizer(param_groups(model, lr, BASE_EPS, optimizer=ADAM))
    rows, probs0, attn0 = [], None, None
    for step in range(STEPS + 1):
        optimizer.zero_grad()
        logits, record = model(None, record=True, inputs=inputs)
        probs, attn = torch.stack(record["probs"]), torch.stack(record["attn"])
        if probs0 is None:
            probs0, attn0 = probs, attn
        rms = torch.stack(record["scores"]).square().mean().sqrt().item()
        rows.append([rms, deviation(probs), (probs - probs0).abs().max().item(), relative_change(attn, attn0),
                     gain_product(model), null_deviation(probs, rms), null_deviation(probs, 1.0)])
        if step < STEPS:
            sum(_objective(t, y, targets, 1) for t, y in zip(graph.loss_inputs, logits)).backward()
            optimizer.step()
    return np.array(rows)


def main() -> None:
    torch.set_num_threads(2)
    graph = deep_transformer(stream="normalized", branch_scale=Mono.of(depth="-1/2"))
    derivations = {
        "derived": derive_for(graph, ADAM),
        "unit": derive_for(graph, ADAM, init={"q_norm": Mono.of(), "k_norm": Mono.of()}),
    }
    print("label    L  step  scoreRMS  dev(probs)  dprobs  dbranch  max|gq*gk|  null(rms)  null(1)   (mean+-sd, 3 seeds)")
    for depth in DEPTHS:
        for label, derivation in derivations.items():
            rules = parameterize(derivation, ADAM)
            runs = np.stack([run(graph, derivation, rules, depth, seed) for seed in SEEDS])
            mean, sd = runs.mean(0), runs.std(0)
            for step in range(STEPS + 1):
                cells = "  ".join(f"{m:.4f}+-{s:.4f}" for m, s in zip(mean[step], sd[step]))
                print(f"{label:7s} {depth:3d}  {step}  {cells}", flush=True)


if __name__ == "__main__":
    main()
