"""Calibrate same-condition repeatability and measure post-filter SDE transfer."""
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
SAME_CONDITION_MARGIN = 0.093
VALIDATION_STARTS = (0, 1_000, 2_000)
HELD_OUT_NULL_STARTS = tuple(range(30_000, 30_720, 24))
TRANSFER_CONDITIONS = ((16, BASE_TOKENS), (BASE_BATCH, 4 * BASE_TOKENS), (BASE_BATCH, 16 * BASE_TOKENS))


@dataclass(frozen=True)
class ExecutedCondition:
    weight: torch.Tensor
    group: dict
    optimizer: EngineOptimizer


def _condition(batch: int, tokens: int, old_beta_rule: bool = False) -> ExecutedCondition:
    if tokens % batch:
        raise ValueError(f"tokens {tokens} must be divisible by batch {batch}")
    rules = parameterize(DERIVATION, MUON, training=FIXED_SCALE)
    shape = Shape(BASE, {"width": 1, "batch": batch / BASE_BATCH, "tokens": tokens / BASE_TOKENS}, {})

    def build(configured_rules):
        model = GraphModel(GRAPH, DERIVATION, configured_rules, shape).double()
        groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=MUON, base_weight_decay=BASE_WEIGHT_DECAY)
        source_names = {id(parameter): key.rsplit("__", 1)[0] for key, parameter in model.params.items()}
        selected = []
        for group in groups:
            parameter = group["params"][0]
            source = GRAPH.params[source_names[id(parameter)]]
            if (parameter.ndim == 2 and group["transform"].normalises_after_filter
                    and all(dimension.size != Mono() for dimension in source.shape)):
                selected.append((group, source.name))
        return model, selected

    initial_rng = torch.get_rng_state()
    model, selected = build(rules)
    if len(selected) != 1:
        names = [group["name"] for group, _ in selected]
        raise ValueError(f"expected one post-filter matrix group, found {names}")
    group, rule_name = selected[0]
    weight = group["params"][0]
    if old_beta_rule:
        rules[rule_name] = replace(rules[rule_name], one_minus_beta1=Mono.of(batch=1, tokens=-1))
        torch.set_rng_state(initial_rng)
        model, selected = build(rules)
        if len(selected) != 1:
            names = [candidate["name"] for candidate, _ in selected]
            raise ValueError(f"expected one post-filter matrix group after rule change, found {names}")
        group, _ = selected[0]
        weight = group["params"][0]
    optimizer = EngineOptimizer([group], momentum=group["betas"][0])
    group = optimizer.param_groups[0]
    return ExecutedCondition(weight, group, optimizer)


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
    reference_prediction = predicted_tail_energy(*reference_condition)
    predictions = {
        str(condition): predicted_tail_energy(*condition) / reference_prediction
        for condition in TRANSFER_CONDITIONS
    }
    blocks = []
    for start in VALIDATION_STARTS:
        seeds = range(start, start + 12)
        reference = _sample(reference_condition, seeds)
        measured = {
            str(condition): paired_log_effect(reference, _sample(condition, seeds))
            for condition in TRANSFER_CONDITIONS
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
        for condition in TRANSFER_CONDITIONS[:2]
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
