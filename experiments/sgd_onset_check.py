"""Executed first steps against onset's brackets: does a peak-sized SGD step over-step, is step k short by the
recurrence's bracket, and is a scale-invariant step (Adam) at its update from step 1?

The shipped path (`derive_for`, `parameterize`, `GraphModel`, `param_groups`, `EngineOptimizer`), beta1 = 0 (step k
reads g_k alone), on the transformer across widths: per parameter and step k the log-log width slope of the RMS change
of its stored weight, against the engine's U_k = mu + (G_k - P) e minus its multiplier (e the update's gradient degree,
P the gradient its lr is sized at), G_k between the unaligned and aligned recurrences' step-k gradients
(`Orders.lower`, `Orders.grad`; equal at step 1).

    python -m experiments.sgd_onset_check [--optimizer adam]
"""
from __future__ import annotations

from dataclasses import replace

import argparse
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.model_zoo import models as M
from tensor_engine.onset import orders
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import BASE_EPS, _classes, _inputs, _mean_loss, _ratios, at_measurement

RAY = {"width": Fraction(1)}
BASE = {"vocab": 32, "d_model": 16, "heads": 2, "head_dim": 8, "d_ff": 32, "ctx": 16}
OPTIMIZERS = {"sgd": SGD, "adam": ADAM}


def predicted(d, optimizer, rules, steps: int) -> dict[str, list[tuple[float, float]]]:
    """Per trained parameter and step: the (lower, upper) bracket of its stored change's width exponent."""
    run = orders(d, optimizer, damping=False)
    out = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        e = optimizer.noise_powers(r.param, r.geometry)[0]
        base = r.mu - rules[name].multiplier
        out[name] = [tuple(float((base + (g - optimizer.step_gradient(r)) * e).at(RAY))
                           for g in (run.lower.at("grad", name, k), run.at("grad", name, k)))
                     for k in range(1, steps + 1)]
    return out


def measured(d, optimizer, rules, ratios, seeds: int, steps: int, lr: float, batch: int,
             seq: int) -> dict[str, np.ndarray]:
    """Per parameter, the [seed, step] width slopes of its RMS stored change (one with a zero change left out)."""
    graph, changes = d.graph, {}     # name -> ratio -> [seed][step]
    optimizer = optimizer.with_base(betas=(0.0, 0.99), eps=BASE_EPS / seq)      # plain SGD, eps per position
    rules = {name: replace(rule, base=optimizer.base) if rule.base else rule for name, rule in rules.items()}
    for ratio in ratios:
        for seed in range(seeds):
            torch.manual_seed(seed)
            shape = Shape(BASE, _ratios("width", ratio), {})
            model = GraphModel(graph, d, rules, shape)
            opt = EngineOptimizer(param_groups(model, lr, optimizer=optimizer))
            single = len(graph.loss_inputs) == 1 and len(graph.loss_inputs[0].dims) == 1
            rows = {}
            for _ in range(steps):
                before = {key: p.detach().clone() for key, p in model.params.items()}
                inputs = _inputs(graph, shape, batch, seq)
                targets = torch.randint(0, _classes(graph, shape), (batch, seq)) if single else None
                opt.zero_grad()
                logits, _ = model(None, inputs=inputs)
                _mean_loss(graph, logits, targets, batch).backward()
                opt.step()
                for key, p in model.params.items():
                    rows.setdefault(key.rsplit("__", 1)[0], []).append(
                        (p.detach() - before[key]).double().pow(2).mean().sqrt().item())
            for name, row in rows.items():
                changes.setdefault(name, {}).setdefault(ratio, []).append(row)
    x = np.log(np.array(ratios, dtype=float))
    return {name: np.array([[np.polyfit(x, [math.log(by_ratio[r][s][k]) for r in ratios], 1)[0]
                             for k in range(steps)] for s in range(seeds)])
            for name, by_ratio in changes.items() if all(v > 0 for r in ratios for s in by_ratio[r] for v in s)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--optimizer", choices=list(OPTIMIZERS), default="sgd")
    ap.add_argument("--ratios", nargs="*", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    args = ap.parse_args()
    torch.set_num_threads(2)
    optimizer = OPTIMIZERS[args.optimizer]
    d = derive_for(at_measurement(M.transformer(), BASE, {}, batch=8, seq=16), optimizer)
    rules = parameterize(d, optimizer)
    pred = predicted(d, optimizer, rules, args.steps)
    slopes = measured(d, optimizer, rules, args.ratios, args.seeds, args.steps, args.lr, 8, 16)
    print(f"{optimizer.name}, widths {args.ratios}, {args.seeds} seeds, lr {args.lr}; slope of the stored change per "
          "step: predicted [lower, upper] | measured mean +- seed sd")
    for name, bracket in pred.items():
        if name in slopes:
            print(f"{name:9} " + " | ".join(
                f"[{lo:+.2f},{hi:+.2f}] {slopes[name][:, k].mean():+.3f}+-{slopes[name][:, k].std(ddof=1):.3f}"
                for k, (lo, hi) in enumerate(bracket)))


if __name__ == "__main__":
    main()
