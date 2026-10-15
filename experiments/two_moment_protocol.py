"""Run fixed-state two-moment validation experiments."""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from scipy.stats import beta, t

from tensor_engine import ADAM, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

DEFAULT_BATCHES = (4, 8)
DEFAULT_DURATIONS = (16, 32)
STATISTICS = ("force", "joint", "forcing", "skew")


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
class Observation:
    estimates: Estimates
    half1: dict[str, torch.Tensor]
    half2: dict[str, torch.Tensor]
    independent: dict[str, torch.Tensor]
    regime: torch.Tensor
    regime_se: torch.Tensor
    updates: int
    parameter_delta: torch.Tensor
    observation_delta: torch.Tensor


@dataclass(frozen=True)
class SeedResult:
    slopes: torch.Tensor
    regime_lower: torch.Tensor
    regime_upper: torch.Tensor


@dataclass(frozen=True)
class Alternative:
    statistic: str
    batch_exponent: float = 0.0
    duration_exponent: float = 0.0

    def __post_init__(self) -> None:
        if self.statistic not in STATISTICS:
            raise ValueError(f"unknown statistic {self.statistic!r}")


@dataclass(frozen=True)
class Decision:
    status: str
    slopes: torch.Tensor
    intervals: torch.Tensor
    rejected: torch.Tensor


@dataclass(frozen=True)
class Calibration:
    margin: float
    center: torch.Tensor
    false_alarms: int
    null_trials: int
    false_alarm_upper: float
    powers: dict[str, float]
    selective_powers: dict[str, float]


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
    crosses = bool(((lower <= 1) & (upper >= 1)).any() |
                   ((lower < 1).any(dim=1) & (upper > 1).any(dim=1)).any())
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
    for group in optimizer.param_groups:
        missing = [model.parameter_name(p) for p in group["params"] if p.grad is None]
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
    before = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    updates = duration // batch
    for _ in range(updates):
        _gradients(model, optimizer,
                   torch.randn(batch, 3, generator=train, dtype=torch.float64),
                   torch.randn(batch, 2, generator=train, dtype=torch.float64))
        optimizer.step()
    after = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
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
    force = torch.stack([estimates.force[k].abs() for k in estimates.force])
    noise = torch.stack([estimates.noise[k] for k in estimates.noise])
    force_se = torch.stack([estimates.force_se[k] for k in estimates.force])
    noise_se = torch.stack([estimates.noise_se[k] for k in estimates.noise])
    denominator = (noise / batch).clamp_min(torch.finfo(noise.dtype).tiny)
    regime = force / denominator
    regime_se = regime * torch.sqrt((force_se / force.clamp_min(torch.finfo(force.dtype).tiny)).square() +
                                    (noise_se / noise.clamp_min(torch.finfo(noise.dtype).tiny)).square())
    return Observation(estimates, half1, half2, independent, regime, regime_se,
                       updates, after - before, after_observation - after)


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

    def se(value: torch.Tensor) -> torch.Tensor:
        return value.std(unbiased=True) / math.sqrt(n)

    return Estimates({k: force_samples[k].mean() for k in keys},
                     {k: noise_samples[k].mean() for k in keys}, joint,
                     {k: forcing_samples[k].mean() for k in keys},
                     {k: skew_samples[k].mean() for k in keys},
                     {k: se(force_samples[k]) for k in keys},
                     {k: se(noise_samples[k]) for k in keys})


def _statistics(estimates: Estimates) -> torch.Tensor:
    force = torch.stack(tuple(estimates.force.values())).abs().mean()
    joint = torch.stack([torch.linalg.matrix_norm(value) / math.sqrt(value.numel())
                         for value in estimates.joint_noise.values()]).mean()
    forcing = torch.stack(tuple(estimates.forcing.values())).abs().mean()
    skew = torch.stack(tuple(estimates.skew_numerator.values())).abs().mean()
    values = torch.stack((force, joint, forcing, skew))
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise RuntimeError(f"non-positive or non-finite fixed-state statistic: {values.tolist()}")
    return values


def fit_axes(values: torch.Tensor, batches: Sequence[int], durations: Sequence[int]) -> torch.Tensor:
    """Fit separate batch and duration exponents on a crossed grid."""
    design = torch.tensor([[1.0, math.log(b), math.log(d)] for b in batches for d in durations],
                          dtype=torch.float64)
    if values.shape[0] != design.shape[0] or torch.linalg.matrix_rank(design) != 3:
        raise ValueError("values must cover a full-rank crossed batch-duration grid")
    return torch.linalg.lstsq(design, values.log()).solution[1:].T.flatten()


def seed_result(seed: int, batches: Sequence[int] = DEFAULT_BATCHES,
                durations: Sequence[int] = DEFAULT_DURATIONS, repetitions: int = 6,
                alternative: Alternative | None = None) -> SeedResult:
    rows, lower, upper = [], [], []
    for batch in batches:
        for duration in durations:
            result = observe(batch, duration, seed, repetitions)
            values = _statistics(result.estimates)
            if alternative is not None:
                index = STATISTICS.index(alternative.statistic)
                values[index] *= batch ** alternative.batch_exponent * duration ** alternative.duration_exponent
            rows.append(values)
            lower.append((result.regime - 1.96 * result.regime_se).clamp_min(0))
            upper.append(result.regime + 1.96 * result.regime_se)
    return SeedResult(fit_axes(torch.stack(rows), batches, durations),
                      torch.stack(lower), torch.stack(upper))


def exact_binomial_upper(false_alarms: int, trials: int, confidence: float = 0.95) -> float:
    if not 0 <= false_alarms <= trials or trials < 1:
        raise ValueError("false alarms must lie between zero and the positive trial count")
    return 1.0 if false_alarms == trials else float(beta.ppf(confidence, false_alarms + 1,
                                                              trials - false_alarms))


def _blocks(seeds: Sequence[int], size: int) -> list[tuple[int, ...]]:
    if len(set(seeds)) != len(seeds) or len(seeds) % size:
        raise ValueError("seeds must be unique and divide into disjoint experiment blocks")
    return [tuple(seeds[i:i + size]) for i in range(0, len(seeds), size)]


def calibrate(calibration_seeds: Sequence[int], held_out_seeds: Sequence[int], *, block_size: int = 3,
              batches: Sequence[int] = DEFAULT_BATCHES, durations: Sequence[int] = DEFAULT_DURATIONS,
              repetitions: int = 6, alternative_exponent: float = 2.0) -> Calibration:
    """Freeze calibration on disjoint experiments, then evaluate independent experiments."""
    if set(calibration_seeds) & set(held_out_seeds):
        raise ValueError("calibration and held-out seed sets must be disjoint")
    calibration = [seed_result(s, batches, durations, repetitions) for s in calibration_seeds]
    center = torch.stack([r.slopes for r in calibration]).mean(0)
    endpoints = []
    for block in _blocks(tuple(range(len(calibration))), block_size):
        sample = torch.stack([calibration[i].slopes - center for i in block])
        radius = float(t.ppf(0.975, block_size - 1)) * sample.std(0, unbiased=True) / math.sqrt(block_size)
        endpoints.append((sample.mean(0).abs() + radius).amax())
    margin = float(torch.stack(endpoints).amax())
    null_results = [seed_result(s, batches, durations, repetitions) for s in held_out_seeds]
    alternatives = {name: [seed_result(s, batches, durations, repetitions,
                                      Alternative(name, duration_exponent=alternative_exponent))
                           for s in held_out_seeds] for name in STATISTICS}

    def decisions(results: list[SeedResult]) -> list[Decision]:
        output = []
        for indices in _blocks(tuple(range(len(results))), block_size):
            chosen = [results[i] for i in indices]
            output.append(decide(torch.stack([r.slopes - center for r in chosen]), margin,
                                 (torch.stack([r.regime_lower for r in chosen]),
                                  torch.stack([r.regime_upper for r in chosen]))))
        return output

    null = decisions(null_results)
    alt = {name: decisions(results) for name, results in alternatives.items()}
    false_alarms = sum(result.status == "falsified" for result in null)
    powers = {name: sum(result.status == "falsified" for result in results) / len(results)
              for name, results in alt.items()}
    selective = {}
    for name, results in alt.items():
        target = STATISTICS.index(name) * 2 + 1
        selective[name] = sum(result.status == "falsified" and
                              bool(result.rejected[target]) and result.rejected.sum() == 1
                              for result in results) / len(results)
    return Calibration(margin, center, false_alarms, len(null),
                       exact_binomial_upper(false_alarms, len(null)), powers, selective)


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU fixed-state protocol smoke run")
    parser.add_argument("--experiments", type=int, default=2)
    args = parser.parse_args()
    count = args.experiments * 3
    print(calibrate(range(100, 100 + count), range(200, 200 + count), repetitions=3))


if __name__ == "__main__":
    main()
