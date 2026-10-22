"""Calibrate and exercise the post-filter SDE transfer detector."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.newton_schulz import correlation_map
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer


GRAPH = mlp(biases=False)
DERIVATION = derive_for(GRAPH, MUON)
BASE = {"in": 16, "hidden": 16, "out": 16}
FIXED_SCALE = TrainingScale(
    stationary_response="centred",
    stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
    integrated_covariance=Mono(),
    axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
    mean_noise_ratio=0.5,
)


def noise_with_decay_run(seed: int, batch: int, tokens: int, old_beta_rule: bool = False) -> float:
    """Run finite-horizon pure noise through the shipped coefficient and group path."""
    torch.manual_seed(seed)
    rules = parameterize(DERIVATION, MUON, training=FIXED_SCALE)
    if old_beta_rule:
        rules["W_h1"] = replace(rules["W_h1"], one_minus_beta1=Mono.of(batch=1, tokens=-1))
    shape = Shape(BASE, {"width": 1, "batch": batch / 4, "tokens": tokens / 512}, {})
    model = GraphModel(GRAPH, DERIVATION, rules, shape).double()
    groups = param_groups(model, 0.01, 1e-10, optimizer=MUON, base_weight_decay=0.1)
    group = next(group for group in groups if group["name"] == "W_h1__0")
    weight = group["params"][0]
    weight.data.zero_()
    beta_factor = rules["W_h1"].one_minus_beta1.value(shape.ratios)
    optimizer = EngineOptimizer([group], momentum=1 - 0.1 * beta_factor)
    tail = []
    for step in range(tokens // batch):
        weight.grad = torch.randn(batch, *weight.shape, dtype=weight.dtype).mean(dim=0)
        optimizer.step()
        if step >= tokens // batch // 2:
            tail.append(float(weight.square().mean().detach()))
    return statistics.fmean(tail)


def paired_log_effect(reference, transfer) -> float:
    """Return the geometric mean of paired ratios."""
    if len(reference) != len(transfer) or len(reference) < 2:
        raise ValueError("paired effects require equal sample counts of at least two")
    return math.exp(statistics.fmean(math.log(right / left) for left, right in zip(reference, transfer)))


def predicted_tail_energy(batch: int, tokens: int) -> float:
    """Approximate tail energy by exact covariance recursion under the declared Gaussian map.

    The Nesterov linear filter is unrolled exactly from its zero state.  Its Gaussian input correlations are
    passed through Muon's documented large-matrix Newton--Schulz correlation-map approximation; the resulting
    normalised directions are then accumulated with the executed coupled-decay recurrence.
    """
    steps = tokens // batch
    # The fixture executes momentum=1 - 0.1 * beta_factor; fixed beta_factor is one.
    mu = 0.9
    taps = np.zeros((steps, steps))
    for t in range(steps):
        taps[t, t] = 1 + mu
        taps[t, :t] = mu ** np.arange(t + 1, 1, -1)
    covariance = taps @ taps.T
    correlation = covariance / np.sqrt(np.outer(np.diag(covariance), np.diag(covariance)))
    direction_correlation = correlation_map(16, 16)(correlation)
    np.fill_diagonal(direction_correlation, 1)
    lr = 0.01 * math.sqrt((batch / 4) / (tokens / 512))
    weight_decay = 0.1 * math.sqrt((batch / 4) / (tokens / 512))
    retain = 1 - lr * weight_decay
    energies = []
    for t in range(1, steps + 1):
        coefficients = lr * retain ** np.arange(t - 1, -1, -1)
        energies.append(float(coefficients @ direction_correlation[:t, :t] @ coefficients))
    return statistics.fmean(energies[steps // 2:])


def _sample(condition, seeds, old=False):
    batch, tokens = condition
    return [noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", type=int, default=80)
    parser.add_argument("--output", type=Path, default=Path("results/sde_post_filter_calibration.json"))
    args = parser.parse_args()
    condition = (4, 512)
    effects = []
    for experiment in range(args.experiments):
        start = 10_000 + 24 * experiment
        left = _sample(condition, range(start, start + 12))
        right = _sample(condition, range(start + 12, start + 24))
        effects.append(abs(math.log(paired_log_effect(left, right))))
    ordered = sorted(effects)
    rank = math.ceil(0.99 * len(ordered)) - 1
    report = {
        "independent_12_pair_null_experiments": args.experiments,
        "absolute_log_effect_quantile": 0.99,
        "order_statistic_rank": rank + 1,
        "margin": ordered[rank],
        "effects": effects,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "effects"}, indent=2))


if __name__ == "__main__":
    main()
