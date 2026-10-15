"""Calibrate and evaluate the prospective two-moment validation protocol."""
from __future__ import annotations

import argparse
import itertools
import math
from dataclasses import dataclass
from typing import Mapping

import torch
from scipy.stats import beta, t

from tensor_engine import ADAM, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

BUDGETS = ((8, 256), (16, 512), (32, 1024), (64, 2048))
CALIBRATION_SEEDS = tuple(range(100, 124))
HELD_OUT_SEEDS = tuple(range(200, 224))


@dataclass(frozen=True)
class Estimates:
    force: dict[str, torch.Tensor]
    noise: dict[str, torch.Tensor]
    joint_noise: dict[tuple[str, str], torch.Tensor]
    forcing: dict[str, torch.Tensor]
    skew_numerator: dict[str, torch.Tensor]
    force_se: dict[str, torch.Tensor]
    noise_se: dict[str, torch.Tensor]


@dataclass(frozen=True)
class Trajectory:
    gradients: dict[str, torch.Tensor]
    updates: dict[str, torch.Tensor]


@dataclass(frozen=True)
class Calibration:
    margin: float
    false_alarms: int
    null_trials: int
    false_alarm_upper: float
    mean_power: float
    joint_power: float
    forcing_power: float
    skew_power: float
    null_controlled: bool


@dataclass(frozen=True)
class Decision:
    status: str
    slopes: torch.Tensor
    intervals: torch.Tensor


def decide(paired_slopes: torch.Tensor, margin: float,
           paired_regime: torch.Tensor | None = None) -> Decision:
    """Apply one Student-t decision to paired seeds x statistics."""
    if paired_slopes.ndim != 2 or paired_slopes.shape[0] < 2:
        raise ValueError("paired slopes must have (at least two seeds, statistics)")
    n = paired_slopes.shape[0]
    mean = paired_slopes.mean(0)
    radius = float(t.ppf(0.975, n - 1)) * paired_slopes.std(0, unbiased=True) / math.sqrt(n)
    intervals = torch.stack((mean - radius, mean + radius), dim=-1)
    invalid = not torch.isfinite(intervals).all()
    regime_crosses = False
    if paired_regime is not None:
        if paired_regime.shape != paired_slopes.shape:
            raise ValueError("paired regime ratios must match paired slopes")
        regime_mean = paired_regime.mean(0)
        regime_radius = float(t.ppf(0.975, n - 1)) * paired_regime.std(0, unbiased=True) / math.sqrt(n)
        regime_crosses = bool(((regime_mean - regime_radius <= 1) &
                               (regime_mean + regime_radius >= 1)).any())
    outside = (intervals[:, 0] > margin) | (intervals[:, 1] < -margin)
    inside = (intervals[:, 0] >= -margin) & (intervals[:, 1] <= margin)
    status = "unresolved" if invalid or regime_crosses else (
        "falsified" if outside.any() else "conditional" if inside.all() else "unresolved")
    return Decision(status, mean, intervals)


def _training_scale() -> TrainingScale:
    return TrainingScale(mean_gradient=Mono.of(tokens="-1/2"), token_noise=Mono(), axis_ranges=())


def shipped_path(batch: int, duration: int) -> tuple[GraphModel, EngineOptimizer]:
    """Construct the public parameterisation and optimizer path for one budget."""
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=_training_scale())
    ratios = {"width": 1.0, "batch": batch / BUDGETS[0][0], "tokens": duration / BUDGETS[0][1]}
    model = GraphModel(graph, derivation, rules, Shape({"in": 3, "hidden": 4, "out": 2}, ratios, {})).double()
    return model, EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM))


def trajectory(batch: int, duration: int, seed: int, steps: int = 6,
               alternative: str | None = None) -> Trajectory:
    """Measure flattened physical-group gradients and updates from actual minibatch steps."""
    if alternative not in (None, "mean", "joint", "forcing", "skew"):
        raise ValueError(f"unknown alternative {alternative!r}")
    torch.manual_seed(seed)
    model, optimizer = shipped_path(batch, duration)
    gradients = {group["name"]: [] for group in optimizer.param_groups}
    updates = {group["name"]: [] for group in optimizer.param_groups}
    generator = torch.Generator().manual_seed(seed + 10_000)
    for step in range(steps):
        x = torch.randn(batch, 3, generator=generator, dtype=torch.float64)
        if alternative == "skew":
            x.exponential_(1, generator=generator).sub_(1)
        if alternative == "joint":
            x[:, 1] = x[:, 0]
        target = torch.randn(batch, 2, generator=generator, dtype=torch.float64)
        if alternative == "mean":
            target = target + duration ** 0.2
        optimizer.zero_grad()
        (prediction,), _ = model(None, inputs={"x": x})
        loss = (prediction - target).square().mean()
        if alternative == "forcing":
            loss = loss * (1 + step / steps)
        loss.backward()
        before = {group["name"]: torch.cat([p.detach().flatten() for p in group["params"]])
                  for group in optimizer.param_groups}
        for group in optimizer.param_groups:
            name = group["name"]
            gradients[name].append(torch.cat([p.grad.detach().flatten() for p in group["params"]]))
        optimizer.step()
        for group in optimizer.param_groups:
            name = group["name"]
            after = torch.cat([p.detach().flatten() for p in group["params"]])
            updates[name].append(after - before[name])
    return Trajectory({k: torch.stack(v) for k, v in gradients.items()},
                      {k: torch.stack(v) for k, v in updates.items()})


def _validated_samples(*samples: Mapping[str, torch.Tensor]) -> tuple[str, ...]:
    keys = tuple(samples[0])
    if any(set(sample) != set(keys) for sample in samples[1:]):
        raise ValueError("moment sample keys must exactly match physical optimizer groups")
    for key in keys:
        shapes = [sample[key].shape for sample in samples]
        if len(set(shapes)) != 1 or len(shapes[0]) != 2:
            raise ValueError(f"moment samples for {key} must have equal (repetition, coordinate) shapes")
    return keys


def estimate(half1: Mapping[str, torch.Tensor], half2: Mapping[str, torch.Tensor],
             independent: Mapping[str, torch.Tensor], batch: int) -> Estimates:
    """Estimate moments for heterogeneous flattened physical groups.

    ``joint_noise[(g,h)]`` is the complete cross-coordinate covariance matrix;
    callers choose and state any scalar contraction rather than an implicit direction.
    ``skew_numerator`` is the unbiased raw third cross-moment, not a normalized-skew estimate.
    """
    keys = _validated_samples(half1, half2, independent)
    full = {k: (half1[k] + half2[k]) / 2 for k in keys}
    difference = {k: (half1[k] - half2[k]) / 2 for k in keys}
    force_samples = {k: (full[k] * independent[k]).mean(-1) for k in keys}
    noise_samples = {k: batch * difference[k].square().mean(-1) for k in keys}
    n = next(iter(half1.values())).shape[0]
    if any(value.shape[0] != n for sample in (half1, half2, independent) for value in sample.values()):
        raise ValueError("all physical groups must have the same repetition count")
    joint = {(g, h): batch * difference[g].T @ difference[h] / n for g in keys for h in keys}
    forcing_samples = {k: (full[k] * independent[k] + difference[k].square()).mean(-1) for k in keys}
    skew_samples = {k: (difference[k].square() * (full[k] - independent[k])).mean(-1) for k in keys}
    def se(value: torch.Tensor) -> torch.Tensor:
        return value.std(unbiased=True) / math.sqrt(n)
    return Estimates(
        {k: force_samples[k].mean() for k in keys},
        {k: noise_samples[k].mean() for k in keys}, joint,
        {k: forcing_samples[k].mean() for k in keys},
        {k: skew_samples[k].mean() for k in keys},
        {k: se(force_samples[k]) for k in keys},
        {k: se(noise_samples[k]) for k in keys},
    )


def _trajectory_slopes(seed: int, alternative: str | None = None) -> torch.Tensor:
    rows = []
    for batch, duration in BUDGETS:
        run = trajectory(batch, duration, seed, alternative=alternative)
        names = tuple(run.gradients)
        # Every statistic is read from backward gradients or the shipped optimizer's parameter displacement.
        force = torch.tensor([run.gradients[n].mean(0).square().mean() for n in names])
        joint = torch.stack([torch.linalg.matrix_norm(
            (run.gradients[g] - run.gradients[g].mean(0)).T @
            (run.gradients[h] - run.gradients[h].mean(0)) / (run.gradients[g].shape[0] - 1)
        ) / math.sqrt(run.gradients[g].shape[1] * run.gradients[h].shape[1]) for g in names for h in names])
        forcing = torch.tensor([(run.gradients[n] * run.updates[n]).mean().abs() for n in names])
        skew = torch.tensor([(run.gradients[n] - run.gradients[n].mean(0)).pow(3).mean().abs()
                             for n in names])
        row = torch.cat((force, joint, forcing, skew))
        rows.append(row)
    values = torch.stack(rows)
    values[values <= 0] = torch.nan
    x = torch.tensor([d for _, d in BUDGETS], dtype=torch.float64).log()
    y = values.log()
    return ((x - x.mean())[:, None] * (y - y.mean(0))).sum(0) / (x - x.mean()).square().sum()


def _resamples(values: torch.Tensor, size: int = 3) -> list[torch.Tensor]:
    combinations = itertools.combinations(range(len(values)), size)
    return [values[list(indices)] for indices in itertools.islice(combinations, 256)]


def exact_binomial_upper(false_alarms: int, trials: int, confidence: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a false-alarm probability."""
    if not 0 <= false_alarms <= trials or trials < 1:
        raise ValueError("false alarms must lie between zero and the positive trial count")
    if false_alarms == trials:
        return 1.0
    return float(beta.ppf(confidence, false_alarms + 1, trials - false_alarms))


def calibrate(calibration_seeds=CALIBRATION_SEEDS, held_out_seeds=HELD_OUT_SEEDS) -> Calibration:
    """Freeze a familywise margin on calibration seeds and evaluate held-out aggregate decisions."""
    null_cal = torch.stack([_trajectory_slopes(seed) for seed in calibration_seeds])
    calibration_trials = _resamples(null_cal)
    endpoints = [decide(sample, 0).intervals.abs().amax() for sample in calibration_trials]
    margin = float(torch.quantile(torch.stack(endpoints), 0.95))
    null = _resamples(torch.stack([_trajectory_slopes(seed) for seed in held_out_seeds]))
    alternatives = {kind: _resamples(torch.stack([_trajectory_slopes(seed, kind)
                                                   for seed in held_out_seeds]))
                    for kind in ("mean", "joint", "forcing", "skew")}
    false_alarms = sum(decide(sample, margin).status == "falsified" for sample in null)
    upper = exact_binomial_upper(false_alarms, len(null))
    powers = {kind: sum(decide(sample, margin).status == "falsified" for sample in trials) / len(trials)
              for kind, trials in alternatives.items()}
    return Calibration(margin, false_alarms, len(null), upper,
                       powers["mean"], powers["joint"], powers["forcing"], powers["skew"], upper <= 0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU calibration and power check for the two-moment protocol")
    parser.add_argument("--seeds", type=int, default=4)
    args = parser.parse_args()
    print(calibrate(CALIBRATION_SEEDS[:args.seeds], HELD_OUT_SEEDS[:args.seeds]))


if __name__ == "__main__":
    main()
