"""Predict and measure post-filter SDE transfer of the tail energy on pure noise (descriptive)."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import MUON, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.calculus import with_settings
from tensor_engine.model_zoo.models import mlp
from tensor_engine.step_correlation import step_gram
from experiments.step_correlation import MeasuredMap
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

GRAPH = mlp(biases=False)
BASE_BETAS = (0.9, 0.99)
RUN = MUON.with_settings(momentum=BASE_BETAS[0])     # Muon's fixed momentum at the base beta1, derived for as run
DERIVATION = derive_for(GRAPH, RUN)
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
VALIDATION_STARTS = (0, 1_000, 2_000)
CONTROL_START = 40_000
MAP_ERROR = 1e-3
TRANSFER_CONDITIONS = ((16, BASE_TOKENS), (BASE_BATCH, 4 * BASE_TOKENS), (BASE_BATCH, 16 * BASE_TOKENS))


def label(condition: tuple[int, int]) -> str:
    return f"{condition[0]}x{condition[1]}"


@dataclass(frozen=True)
class ExecutedCondition:
    weight: torch.Tensor
    group: dict
    optimizer: EngineOptimizer


def _condition(batch: int, tokens: int, old_beta_rule: bool = False) -> ExecutedCondition:
    if tokens % batch:
        raise ValueError(f"tokens {tokens} must be divisible by batch {batch}")
    rules = parameterize(DERIVATION, RUN, training=FIXED_SCALE)
    shape = Shape(BASE, {"width": 1, "batch": batch / BASE_BATCH, "tokens": tokens / BASE_TOKENS}, {})
    model = GraphModel(GRAPH, DERIVATION, rules, shape).double()
    groups = param_groups(model, BASE_LR, BASE_EPS, optimizer=RUN, base_weight_decay=BASE_WEIGHT_DECAY,
                          base_betas=BASE_BETAS)
    selected = []
    for group in groups:
        parameter = group["params"][0]
        source_name = group["name"].rsplit("__", 1)[0]   # param_groups' engine_name for a GraphModel key
        if source_name not in GRAPH.params:
            raise ValueError(f"group {group['name']} does not name a graph parameter ({source_name})")
        source = GRAPH.params[source_name]
        if (parameter.ndim == 2 and group["transform"].normalises_after_filter
                and all(dimension.size != Mono() for dimension in source.shape)):
            selected.append(group)
    if len(selected) != 1:
        raise ValueError(f"experiment restriction: expected one 2-D post-filter matrix group, found {[group['name'] for group in selected]}")
    group = old_beta_rule_group(selected[0], batch, tokens) if old_beta_rule else selected[0]
    optimizer = EngineOptimizer([group])
    return ExecutedCondition(group["params"][0], optimizer.param_groups[0], optimizer)


def old_beta_rule_group(group: dict, batch: int, tokens: int) -> dict:
    """A control: ``group`` run on purpose at the earlier rule, 1 - beta1 scaled with SDE time ((batch / base batch) /
    (tokens / base tokens)), as its beta1 and Muon's momentum. Not the derived rules, so it carries no contract."""
    beta1 = 1 - (1 - group["betas"][0]) * (batch / BASE_BATCH) * (BASE_TOKENS / tokens)
    transform = with_settings(group["transform"], momentum=beta1)
    rest = {key: value for key, value in group.items() if key != "contract"}
    return {**rest, "betas": (beta1, group["betas"][1]), "transform": transform,
            "optimizer": RUN.with_settings(momentum=beta1)}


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


def predicted_tail_energy(batch: int, tokens: int) -> tuple[float, float, float]:
    """(low, central, high) tail energy from the filter/map/decay covariance recursion.

    low / high shift every off-diagonal step correlation by minus / plus the measured map's standard error plus its
    interpolation estimate (`experiments.step_correlation.MeasuredMapView.interpolation_error`): a first-order band on
    the map's own error, not a bound.
    """
    condition = _condition(batch, tokens)
    group = condition.group
    transform = group["transform"]
    steps = tokens // batch
    response_map = MeasuredMap(transform.stateless_step(), *condition.weight.shape,
                              transform.correlation_map(*condition.weight.shape)).refine(MAP_ERROR)
    band = response_map.standard_error + response_map.interpolation_error
    direction_correlation = step_gram(transform.momentum_filter(group["betas"]), response_map, 0, steps)
    retain = 1 - group["lr"] * group["weight_decay"]
    powers = retain ** np.arange(steps)[::-1]

    def tail_energy(shift: float) -> float:
        energies = []
        energy = 0.0
        for t in range(steps):
            cross = (direction_correlation[t, :t] + shift) @ powers[steps - t:]
            energy = retain * retain * energy + group["lr"] ** 2 * (1 + 2 * retain * cross)
            energies.append(float(energy))
        return statistics.fmean(energies[steps // 2:])

    return tail_energy(-band), tail_energy(0.0), tail_energy(band)


def validate() -> dict:
    reference_condition = (BASE_BATCH, BASE_TOKENS)
    reference = predicted_tail_energy(*reference_condition)
    predictions = {}
    for condition in TRANSFER_CONDITIONS:
        low, central, high = predicted_tail_energy(*condition)
        predictions[label(condition)] = {
            "ratio": central / reference[1],
            "band": (low / reference[2], high / reference[0]),
        }
    blocks = []
    for start in VALIDATION_STARTS:
        seeds = range(start, start + 12)
        base = _sample(reference_condition, seeds)
        measured = {label(condition): paired_log_effect(base, _sample(condition, seeds))
                    for condition in TRANSFER_CONDITIONS}
        blocks.append({"start": start, "measured": measured})
    seeds = range(CONTROL_START, CONTROL_START + 12)
    base = _sample(reference_condition, seeds)
    old_beta_rule = {label(condition): paired_log_effect(base, _sample(condition, seeds, True))
                     for condition in TRANSFER_CONDITIONS[:2]}
    return {"predictions": predictions, "blocks": blocks, "old_beta_rule": old_beta_rule}


def _sample(condition, seeds, old_beta_rule=False):
    batch, tokens = condition
    return [noise_with_decay_run(seed, batch, tokens, old_beta_rule) for seed in seeds]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/sde_post_filter.json"))
    args = parser.parse_args()
    report = validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
