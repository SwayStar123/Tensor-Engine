"""Calibrate and exercise the post-filter SDE transfer detector."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.sampled_map import null_correlation_map
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.walk import step_gram

GRAPH = mlp(biases=False)
DERIVATION = derive_for(GRAPH, MUON)
BASE = {"in": 16, "hidden": 16, "out": 16}
BASE_BATCH = 4
BASE_TOKENS = 512
BASE_LR = 0.01
BASE_EPS = 1e-10
BASE_WEIGHT_DECAY = 0.1
FIXED_SCALE = TrainingScale(
    stationary_response="centred",
    stationary_mean_response=Mono.of(batch="1/2", tokens="-1/2"),
    integrated_covariance=Mono(),
    axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
    mean_noise_ratio=0.5,
)

# The maximum of 299 exchangeable statistics is a 95%-confidence upper tolerance
# bound for 99% of the null distribution: 1 - 0.99**299 = 0.9505.
CALIBRATION_BLOCKS = 299
CALIBRATION_SEED = 10_000
CALIBRATION_STRIDE = 24
CALIBRATION_MARGIN = 0.093
VALIDATION_STARTS = (0, 1_000, 2_000)
HELD_OUT_NULL_STARTS = tuple(range(30_000, 30_720, 24))


@dataclass(frozen=True)
class ExecutedCondition:
    rule_name: str
    weight: torch.Tensor
    group: dict
    optimizer: EngineOptimizer


def _condition(batch: int, tokens: int, old_beta_rule: bool = False) -> ExecutedCondition:
    if tokens % batch:
        raise ValueError(f"tokens {tokens} must be divisible by batch {batch}")
    rules = parameterize(DERIVATION, MUON, training=FIXED_SCALE)
    shape = Shape(BASE, {"width": 1, "batch": batch / BASE_BATCH, "tokens": tokens / BASE_TOKENS}, {})
    candidates = [parameter for parameter in GRAPH.params.values()
                  if len(parameter.shape) == 2 and all(d.size != Mono() for d in parameter.shape)]
    if len(candidates) != 1:
        raise ValueError(f"expected one all-growing matrix parameter, found {[p.name for p in candidates]}")
    rule_name = candidates[0].name
    if old_beta_rule:
        rules[rule_name] = replace(rules[rule_name], one_minus_beta1=Mono.of(batch=1, tokens=-1))
    model = GraphModel(GRAPH, DERIVATION, rules, shape).double()
    weights = [weight for key, weight in model.params.items() if key.rsplit("__", 1)[0] == rule_name]
    if len(weights) != 1:
        raise ValueError(f"parameter {rule_name!r} has {len(weights)} executed copies")
    weight = weights[0]

    groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=MUON, base_weight_decay=BASE_WEIGHT_DECAY)
    selected = [group for group in groups if group["params"][0] is weight]
    if len(selected) != 1:
        raise ValueError(f"parameter {rule_name!r} has {len(selected)} optimizer groups")
    optimizer = EngineOptimizer(selected, momentum=selected[0]["betas"][0])
    group = optimizer.param_groups[0]
    if not group["transform"].normalises_after_filter:
        raise ValueError(f"parameter {rule_name!r} uses non-post-filter transform {group['transform']}")
    return ExecutedCondition(rule_name, weight, group, optimizer)


def noise_with_decay_run(seed: int, batch: int, tokens: int, old_beta_rule: bool = False) -> float:
    """Run finite-horizon pure noise through the shipped coefficient and group path."""
    torch.manual_seed(seed)
    condition = _condition(batch, tokens, old_beta_rule)
    condition.weight.data.zero_()
    tail = []
    steps = tokens // batch
    for step in range(steps):
        condition.weight.grad = torch.randn(
            batch, *condition.weight.shape, dtype=condition.weight.dtype
        ).mean(dim=0)
        condition.optimizer.step()
        if step >= steps // 2:
            tail.append(float(condition.weight.square().mean().detach()))
    return statistics.fmean(tail)


def paired_log_effect(reference, transfer) -> float:
    """Return the geometric mean of paired ratios."""
    if len(reference) != len(transfer) or len(reference) < 2:
        raise ValueError("paired effects require equal sample counts of at least two")
    return math.exp(statistics.fmean(math.log(right / left) for left, right in zip(reference, transfer)))


def predicted_tail_energy(batch: int, tokens: int) -> float:
    """Approximate tail energy from the filter/map/decay covariance recursion."""
    condition = _condition(batch, tokens)
    group = condition.group
    transform = group["transform"]
    steps = tokens // batch
    response_map = null_correlation_map(transform, *condition.weight.shape).refine(1e-3)
    direction_correlation = step_gram(transform.momentum_filter(group["betas"]), response_map, 0, steps)
    retain = 1 - group["lr"] * group["weight_decay"]
    energies = []
    energy = 0.0
    for t in range(steps):
        cross = direction_correlation[t, :t] @ retain ** np.arange(t - 1, -1, -1)
        energy = retain * retain * energy + group["lr"] ** 2 * (1 + 2 * retain * cross)
        energies.append(float(energy))
    return statistics.fmean(energies[steps // 2:])


def _sample(condition, seeds, old=False):
    batch, tokens = condition
    return [noise_with_decay_run(seed, batch, tokens, old) for seed in seeds]


def calibrate(blocks: int = CALIBRATION_BLOCKS) -> dict:
    effects = []
    for experiment in range(blocks):
        start = CALIBRATION_SEED + CALIBRATION_STRIDE * experiment
        left = _sample((BASE_BATCH, BASE_TOKENS), range(start, start + 12))
        right = _sample((BASE_BATCH, BASE_TOKENS), range(start + 12, start + 24))
        effects.append(abs(math.log(paired_log_effect(left, right))))
    return {
        "independent_12_pair_null_experiments": blocks,
        "seed_start": CALIBRATION_SEED,
        "seed_stride": CALIBRATION_STRIDE,
        "null_content": 0.99,
        "confidence": 1 - 0.99 ** blocks,
        "order_statistic_rank": blocks,
        "margin": max(effects),
        "effects": effects,
    }


def validate() -> dict:
    reference_condition = (BASE_BATCH, BASE_TOKENS)
    transfers = ((16, BASE_TOKENS), (BASE_BATCH, 4 * BASE_TOKENS), (BASE_BATCH, 16 * BASE_TOKENS))
    reference_prediction = predicted_tail_energy(*reference_condition)
    predictions = {
        str(condition): predicted_tail_energy(*condition) / reference_prediction for condition in transfers
    }
    blocks = []
    for start in VALIDATION_STARTS:
        seeds = range(start, start + 12)
        reference = _sample(reference_condition, seeds)
        measured = {
            str(condition): paired_log_effect(reference, _sample(condition, seeds)) for condition in transfers
        }
        blocks.append({"start": start, "measured": measured})
    nulls = []
    for start in HELD_OUT_NULL_STARTS:
        left = _sample(reference_condition, range(start, start + 12))
        right = _sample(reference_condition, range(start + 12, start + 24))
        nulls.append(paired_log_effect(left, right))
    control_seeds = range(40_000, 40_012)
    control_reference = _sample(reference_condition, control_seeds)
    controls = {
        str(condition): paired_log_effect(control_reference, _sample(condition, control_seeds, old=True))
        for condition in transfers[:2]
    }
    return {"predictions": predictions, "blocks": blocks, "held_out_nulls": nulls, "old_rule": controls}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("calibrate", "validate"), default="calibrate")
    parser.add_argument("--blocks", type=int, default=CALIBRATION_BLOCKS)
    parser.add_argument("--output", type=Path, default=Path("results/sde_post_filter.json"))
    args = parser.parse_args()
    report = calibrate(args.blocks) if args.mode == "calibrate" else validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = report if args.mode == "validate" else {key: value for key, value in report.items() if key != "effects"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
