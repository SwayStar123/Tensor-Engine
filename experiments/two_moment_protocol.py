"""Run fixed-state two-moment validation experiments."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from scipy.stats import t

from tensor_engine import ADAM, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

DEFAULT_BATCHES = (4, 8)
DEFAULT_DURATIONS = (16, 32)


@dataclass(frozen=True)
class Estimates:
    force: dict[str, torch.Tensor]
    noise: dict[str, torch.Tensor]
    joint_noise: dict[tuple[str, str], torch.Tensor]
    forcing: dict[str, torch.Tensor]
    skew_numerator: dict[str, torch.Tensor]
    force_se: dict[str, torch.Tensor]
    noise_se: dict[str, torch.Tensor]
    regime_lower: dict[str, torch.Tensor]
    regime_upper: dict[str, torch.Tensor]


@dataclass(frozen=True)
class Observation:
    estimates: Estimates
    half1: dict[str, torch.Tensor]
    half2: dict[str, torch.Tensor]
    independent: dict[str, torch.Tensor]
    regime_lower: torch.Tensor
    regime_upper: torch.Tensor
    updates: int
    parameter_delta: dict[str, torch.Tensor]
    observation_delta: torch.Tensor


@dataclass(frozen=True)
class SeedResult:
    slopes: torch.Tensor
    regime_lower: torch.Tensor
    regime_upper: torch.Tensor


@dataclass(frozen=True)
class Decision:
    status: str
    slopes: torch.Tensor
    intervals: torch.Tensor
    rejected: torch.Tensor


def decide(paired_slopes: torch.Tensor, margin: float,
           regime_bounds: tuple[torch.Tensor, torch.Tensor]) -> Decision:
    """Apply a Student-t decision to one independent seed block."""
    if paired_slopes.ndim != 2 or paired_slopes.shape[0] < 2:
        raise ValueError("paired slopes must have (at least two seeds, statistics)")
    lower, upper = regime_bounds
    if lower.shape != upper.shape or lower.shape[0] != paired_slopes.shape[0]:
        raise ValueError("regime bounds must have matching seed dimensions")
    n = paired_slopes.shape[0]
    mean = paired_slopes.mean(0)
    radius = float(t.ppf(0.975, n - 1)) * paired_slopes.std(0, unbiased=True) / math.sqrt(n)
    intervals = torch.stack((mean - radius, mean + radius), dim=-1)
    rejected = (intervals[:, 0] > margin) | (intervals[:, 1] < -margin)
    accepted = (intervals[:, 0] >= -margin) & (intervals[:, 1] <= margin)
    crosses = not (bool((upper < 0).all()) or bool((lower > 0).all()))
    invalid = not torch.isfinite(intervals).all() or not torch.isfinite(lower).all() or not torch.isfinite(upper).all()
    status = "unresolved" if invalid or crosses else (
        "falsified" if rejected.any() else "conditional" if accepted.all() else "unresolved")
    return Decision(status, mean, intervals, rejected)


def _training_scale() -> TrainingScale:
    return TrainingScale(mean_gradient=Mono.of(tokens="-1/2"), token_noise=Mono(), axis_ranges=())


def shipped_path(batch: int, duration: int) -> tuple[GraphModel, EngineOptimizer]:
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=_training_scale())
    ratios = {"width": 1.0, "batch": batch / DEFAULT_BATCHES[0],
              "tokens": duration / DEFAULT_DURATIONS[0]}
    model = GraphModel(graph, derivation, rules, Shape({"in": 3, "hidden": 4, "out": 2}, ratios, {})).double()
    return model, EngineOptimizer(param_groups(model, 1e-2, 1e-8, optimizer=ADAM))


def _gradients(model: GraphModel, optimizer: EngineOptimizer, x: torch.Tensor,
               target: torch.Tensor) -> dict[str, torch.Tensor]:
    optimizer.zero_grad()
    (prediction,), _ = model(None, inputs={"x": x})
    (prediction - target).square().mean().backward()
    result = {}
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    for group in optimizer.param_groups:
        missing = [names[id(p)] for p in group["params"] if p.grad is None]
        if missing:
            raise RuntimeError(f"backward produced no gradient for {group['name']}: {missing}")
        result[group["name"]] = torch.cat([p.grad.detach().flatten().clone() for p in group["params"]])
    return result


def _batch(model: GraphModel, optimizer: EngineOptimizer, size: int,
           generator: torch.Generator) -> dict[str, torch.Tensor]:
    x = torch.randn(size, 3, generator=generator, dtype=torch.float64)
    target = torch.randn(size, 2, generator=generator, dtype=torch.float64)
    return _gradients(model, optimizer, x, target)


def observe(batch: int, duration: int, seed: int, repetitions: int = 6) -> Observation:
    """Train for D/B updates, then measure independent gradients without updating."""
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if duration % batch:
        raise ValueError(f"duration {duration} must be divisible by batch {batch}")
    if repetitions < 2:
        raise ValueError("fixed-state estimation needs at least two repetitions")
    torch.manual_seed(seed)
    model, optimizer = shipped_path(batch, duration)
    train = torch.Generator().manual_seed(seed + 10_000)
    before = {group["name"]: torch.cat([p.detach().flatten().clone() for p in group["params"]])
              for group in optimizer.param_groups}
    updates = duration // batch
    for _ in range(updates):
        _gradients(model, optimizer,
                   torch.randn(batch, 3, generator=train, dtype=torch.float64),
                   torch.randn(batch, 2, generator=train, dtype=torch.float64))
        optimizer.step()
    after = {group["name"]: torch.cat([p.detach().flatten().clone() for p in group["params"]])
             for group in optimizer.param_groups}
    after_flat = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    sample = torch.Generator().manual_seed(seed + 20_000)
    arms = [{}, {}, {}]
    for _ in range(repetitions):
        for destination, size in zip(arms, (batch // 2, batch // 2, batch)):
            values = _batch(model, optimizer, size, sample)
            for name, value in values.items():
                destination.setdefault(name, []).append(value)
    half1, half2, independent = ({k: torch.stack(v) for k, v in arm.items()} for arm in arms)
    estimates = estimate(half1, half2, independent, batch)
    after_observation = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    lower = torch.stack(tuple(estimates.regime_lower.values()))
    upper = torch.stack(tuple(estimates.regime_upper.values()))
    delta = {name: after[name] - before[name] for name in before}
    return Observation(estimates, half1, half2, independent, lower, upper,
                       updates, delta, after_observation - after_flat)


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
    """Estimate moments from independent full- and half-batch gradients."""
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
    regime_samples = {k: (full[k] * independent[k] - difference[k].square()).mean(-1) for k in keys}

    def se(value: torch.Tensor) -> torch.Tensor:
        return value.std(unbiased=True) / math.sqrt(n)

    critical = float(t.ppf(0.975, n - 1))
    regime_radius = {k: critical * se(regime_samples[k]) for k in keys}
    return Estimates({k: force_samples[k].mean() for k in keys},
                     {k: noise_samples[k].mean() for k in keys}, joint,
                     {k: forcing_samples[k].mean() for k in keys},
                     {k: skew_samples[k].mean() for k in keys},
                     {k: se(force_samples[k]) for k in keys},
                     {k: se(noise_samples[k]) for k in keys},
                     {k: regime_samples[k].mean() - regime_radius[k] for k in keys},
                     {k: regime_samples[k].mean() + regime_radius[k] for k in keys})


def _statistics(estimates: Estimates) -> torch.Tensor:
    force = torch.stack(tuple(estimates.force.values())).mean()
    joint = torch.stack([torch.linalg.matrix_norm(value) / math.sqrt(value.numel())
                         for value in estimates.joint_noise.values()]).mean()
    forcing = torch.stack(tuple(estimates.forcing.values())).mean()
    skew = torch.stack(tuple(estimates.skew_numerator.values())).mean()
    values = torch.stack((force, joint, forcing, skew))
    if not torch.isfinite(values).all():
        raise RuntimeError(f"non-finite fixed-state statistic: {values.tolist()}")
    return values


def fit_axes(values: torch.Tensor, batches: Sequence[int], durations: Sequence[int]) -> torch.Tensor:
    """Fit signed additive slopes against log batch and log duration."""
    design = torch.tensor([[1.0, math.log(b), math.log(d)] for b in batches for d in durations],
                          dtype=torch.float64)
    if values.shape[0] != design.shape[0] or torch.linalg.matrix_rank(design) != 3:
        raise ValueError("values must cover a full-rank crossed batch-duration grid")
    return torch.linalg.lstsq(design, values).solution[1:].T.flatten()


def seed_result(seed: int, batches: Sequence[int] = DEFAULT_BATCHES,
                durations: Sequence[int] = DEFAULT_DURATIONS, repetitions: int = 6) -> SeedResult:
    rows, lower, upper = [], [], []
    for batch in batches:
        for duration in durations:
            result = observe(batch, duration, seed, repetitions)
            values = _statistics(result.estimates)
            rows.append(values)
            lower.append(result.regime_lower)
            upper.append(result.regime_upper)
    return SeedResult(fit_axes(torch.stack(rows), batches, durations),
                      torch.stack(lower), torch.stack(upper))
