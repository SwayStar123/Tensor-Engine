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
DEFAULT_REPETITIONS = 64


@dataclass(frozen=True)
class Estimates:
    force: dict[str, torch.Tensor]
    noise: dict[str, torch.Tensor]
    joint_noise: dict[tuple[str, str], torch.Tensor]
    forcing: dict[str, torch.Tensor]
    skew_numerator: dict[str, torch.Tensor]
    standard_errors: dict[str, torch.Tensor]
    regime: torch.Tensor
    regime_se: torch.Tensor
    degrees_freedom: int


@dataclass(frozen=True)
class Observation:
    estimates: Estimates
    half1: dict[str, torch.Tensor]
    half2: dict[str, torch.Tensor]
    independent: dict[str, torch.Tensor]
    regime: torch.Tensor
    regime_se: torch.Tensor
    updates: int
    parameter_delta: dict[str, torch.Tensor]
    observation_delta: torch.Tensor


@dataclass(frozen=True)
class SeedResult:
    statistic_names: tuple[str, ...]
    slopes: torch.Tensor
    slope_se: torch.Tensor
    regime: torch.Tensor
    regime_se: torch.Tensor
    degrees_freedom: int


@dataclass(frozen=True)
class Decision:
    status: str
    slopes: torch.Tensor
    intervals: torch.Tensor
    rejected: torch.Tensor


def decide(paired_slopes: torch.Tensor, margin: float,
           regime_statistics: tuple[torch.Tensor, torch.Tensor, int],
           paired_ses: torch.Tensor) -> Decision:
    """Decide with Bonferroni bounds over seeds, grid points, groups and contrasts."""
    if paired_slopes.ndim != 3 or paired_slopes.shape[0] < 2 or paired_slopes.shape[-1] != 2:
        raise ValueError("paired slopes must have (at least two seeds, statistics, two axes)")
    regime, regime_se, regime_df = regime_statistics
    if regime.shape != regime_se.shape or regime.shape[0] != paired_slopes.shape[0]:
        raise ValueError("regime statistics must have matching seed dimensions")
    n = paired_slopes.shape[0]
    mean = paired_slopes.mean(0)
    hypotheses = paired_slopes[0].numel()
    critical = float(t.ppf(1 - 0.05 / (2 * hypotheses), n - 1))
    if paired_ses.shape != paired_slopes.shape:
        raise ValueError("slope standard errors must match slopes")
    radius = critical * torch.sqrt(paired_slopes.var(0, unbiased=True) / n +
                                   paired_ses.square().sum(0) / n ** 2)
    intervals = torch.stack((mean - radius, mean + radius), dim=-1)
    rejected = (intervals[..., 0] > margin) | (intervals[..., 1] < -margin)
    accepted = (intervals[..., 0] >= -margin) & (intervals[..., 1] <= margin)
    if regime.ndim != 4 or regime.shape[2] != 2:
        raise ValueError("regime statistics must retain seed, grid, contrast and group dimensions")
    regime_hypotheses = regime.numel()
    regime_critical = float(t.ppf(1 - 0.05 / (2 * regime_hypotheses), regime_df))
    lower = regime - regime_critical * regime_se
    upper = regime + regime_critical * regime_se
    reduce = (0, 1)
    valid_regime = (upper < 0).all(dim=reduce) | (lower > 0).all(dim=reduce)
    crosses = not bool(valid_regime.all())
    invalid = (not torch.isfinite(intervals).all() or not torch.isfinite(lower).all()
               or not torch.isfinite(upper).all())
    status = ("falsified" if bool(rejected.nan_to_num().any()) else
              "unresolved" if invalid or crosses else
              "conditional" if bool(accepted.all()) else "unresolved")
    return Decision(status, mean, intervals, rejected)


def _training_scale() -> TrainingScale:
    return TrainingScale(mean_gradient=Mono.of(tokens="-1/2"), token_noise=Mono(), axis_ranges=())


def shipped_path(batch: int, duration: int,
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 ) -> tuple[GraphModel, EngineOptimizer]:
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM,
                         training=_training_scale() if training is None else training)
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


def observe(batch: int, duration: int, seed: int, repetitions: int = DEFAULT_REPETITIONS,
            training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> Observation:
    """Train for D/B updates, then measure independent gradients without updating."""
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if duration % batch:
        raise ValueError(f"duration {duration} must be divisible by batch {batch}")
    if repetitions < 2:
        raise ValueError("fixed-state estimation needs at least two repetitions")
    grid_seed = seed + 1_000_003 * batch + 10_000_019 * duration
    torch.manual_seed(grid_seed)
    model, optimizer = shipped_path(batch, duration, training)
    train = torch.Generator().manual_seed(grid_seed + 10_000)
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
    sample = torch.Generator().manual_seed(grid_seed + 20_000)
    arms = [{}, {}, {}]
    for _ in range(repetitions):
        for destination, size in zip(arms, (batch // 2, batch // 2, batch)):
            values = _batch(model, optimizer, size, sample)
            for name, value in values.items():
                destination.setdefault(name, []).append(value)
    half1, half2, independent = ({k: torch.stack(v) for k, v in arm.items()} for arm in arms)
    estimates = estimate(half1, half2, independent, batch, duration)
    after_observation = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    delta = {name: after[name] - before[name] for name in before}
    return Observation(estimates, half1, half2, independent, estimates.regime, estimates.regime_se,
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
             independent: Mapping[str, torch.Tensor], batch: int, duration: int) -> Estimates:
    """Estimate moments from independent full- and half-batch gradients."""
    keys = _validated_samples(half1, half2, independent)
    full = {k: (half1[k] + half2[k]) / 2 for k in keys}
    difference = {k: (half1[k] - half2[k]) / 2 for k in keys}
    force_samples = {k: (full[k] * independent[k]).mean(-1) for k in keys}
    noise_samples = {k: batch * difference[k].square().mean(-1) for k in keys}
    n = next(iter(half1.values())).shape[0]
    if any(value.shape[0] != n for sample in (half1, half2, independent) for value in sample.values()):
        raise ValueError("all physical groups must have the same repetition count")
    joint_samples = {(g, h): batch * difference[g].unsqueeze(2) * difference[h].unsqueeze(1)
                     for g in keys for h in keys}
    joint = {pair: samples.mean(0) for pair, samples in joint_samples.items()}
    forcing_samples = {k: (full[k] * independent[k] + difference[k].square()).mean(-1) for k in keys}
    skew_samples = {k: (difference[k].square() * (full[k] - independent[k])).mean(-1) for k in keys}

    def scalar_joint(pair: tuple[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
        matrix = joint[pair]
        norm = torch.linalg.matrix_norm(matrix)
        value = norm / math.sqrt(matrix.numel())
        if norm == 0:
            return value, torch.tensor(float("inf"), dtype=value.dtype)
        gradient = matrix / (math.sqrt(matrix.numel()) * norm)
        influences = (joint_samples[pair] * gradient).sum((1, 2))
        return value, influences.std(unbiased=True) / math.sqrt(n)

    def se(value: torch.Tensor) -> torch.Tensor:
        return value.std(unbiased=True) / math.sqrt(n)

    joint_scalars = {pair: scalar_joint(pair) for pair in joint}
    standard_errors = {f"force[{k}]": se(force_samples[k]) for k in keys}
    standard_errors.update({f"joint_noise[{g},{h}]": joint_scalars[(g, h)][1]
                            for g in keys for h in keys})
    standard_errors.update({f"forcing[{k}]": se(forcing_samples[k]) for k in keys})
    standard_errors.update({f"skew_numerator[{k}]": se(skew_samples[k]) for k in keys})
    regime, regime_se = [], []
    for scale in (duration, batch):
        centers, errors = [], []
        for key in keys:
            force = force_samples[key]
            noise = noise_samples[key]
            force_mean, noise_mean = force.mean(), noise.mean()
            if noise_mean <= 0:
                centers.append(torch.tensor(float("nan"), dtype=force.dtype))
                errors.append(torch.tensor(float("inf"), dtype=force.dtype))
                continue
            centers.append(scale * force_mean / noise_mean - 1)
            paired = scale * (force - force_mean) / noise_mean
            paired -= scale * force_mean * (noise - noise_mean) / noise_mean.square()
            errors.append(paired.std(unbiased=True) / math.sqrt(n))
        regime.append(torch.stack(centers))
        regime_se.append(torch.stack(errors))
    return Estimates({k: force_samples[k].mean() for k in keys},
                     {k: noise_samples[k].mean() for k in keys}, joint,
                     {k: forcing_samples[k].mean() for k in keys},
                     {k: skew_samples[k].mean() for k in keys},
                     standard_errors, torch.stack(regime), torch.stack(regime_se), n - 1)


def _statistics(estimates: Estimates) -> tuple[tuple[str, ...], torch.Tensor, torch.Tensor]:
    names = tuple(estimates.force)
    entries = [(f"force[{name}]", estimates.force[name]) for name in names]
    entries.extend((f"joint_noise[{left},{right}]",
                    torch.linalg.matrix_norm(estimates.joint_noise[(left, right)]) /
                    math.sqrt(estimates.joint_noise[(left, right)].numel()))
                   for left in names for right in names)
    entries.extend((f"forcing[{name}]", estimates.forcing[name]) for name in names)
    entries.extend((f"skew_numerator[{name}]", estimates.skew_numerator[name]) for name in names)
    statistic_names = tuple(name for name, _ in entries)
    values = torch.stack(tuple(value for _, value in entries))
    if not torch.isfinite(values).all():
        failed = [name for name, value in entries if not torch.isfinite(value)]
        raise RuntimeError(f"non-finite fixed-state statistics: {failed}")
    errors = torch.stack(tuple(estimates.standard_errors[name] for name in statistic_names))
    return statistic_names, values, errors


def fit_axes(values: torch.Tensor, standard_errors: torch.Tensor, degrees_freedom: int,
             batches: Sequence[int], durations: Sequence[int],
             statistic_names: Sequence[str] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit log exponents; an unidentified sign yields NaNs rather than an exception."""
    design = torch.tensor([[1.0, math.log(b), math.log(d)] for b in batches for d in durations],
                          dtype=torch.float64)
    if (values.ndim not in (1, 2) or values.shape[0] != design.shape[0]
            or standard_errors.shape != values.shape or torch.linalg.matrix_rank(design) != 3):
        raise ValueError("values must cover a full-rank crossed batch-duration grid")
    columns = values.unsqueeze(1) if values.ndim == 1 else values
    errors = standard_errors.unsqueeze(1) if standard_errors.ndim == 1 else standard_errors
    labels = tuple(statistic_names or (f"column {index}" for index in range(columns.shape[1])))
    if len(labels) != columns.shape[1]:
        raise ValueError("statistic names must match value columns")
    critical = float(t.ppf(0.975, degrees_freedom))
    identified = (torch.isfinite(columns) & torch.isfinite(errors) &
                  ((columns.abs() - critical * errors) > 0)).all(0)
    identified &= (columns > 0).all(0) | (columns < 0).all(0)
    slopes = torch.full((columns.shape[1], 2), float("nan"), dtype=columns.dtype)
    slope_se = torch.full_like(slopes, float("nan"))
    inverse = torch.linalg.pinv(design)
    for index in range(columns.shape[1]):
        if not bool(identified[index]):
            continue
        log_se = errors[:, index] / columns[:, index].abs()
        slopes[index] = (inverse @ columns[:, index].abs().log())[1:]
        covariance = inverse @ torch.diag(log_se.square()) @ inverse.T
        slope_se[index] = covariance.diag()[1:].sqrt()
    return slopes, slope_se


def _scale_factors(names: Sequence[str], batches: Sequence[int], durations: Sequence[int],
                   training: TrainingScale | Mapping[str, TrainingScale]) -> torch.Tensor:
    scales = ({name: training for name in names} if isinstance(training, TrainingScale) else dict(training))
    if set(scales) != set(names):
        raise ValueError("training scales must exactly match physical optimizer groups")
    factors = []
    for batch in batches:
        for duration in durations:
            ratios = {"batch": batch / batches[0], "tokens": duration / durations[0]}
            a = {name: scales[name].moments()[0].value(ratios) for name in names}
            b = {name: scales[name].moments()[1].value(ratios) for name in names}
            row = [a[name] ** 2 for name in names]
            row.extend((duration / durations[0]) * a[left] * a[right]
                       for left in names for right in names)
            row.extend(b[name] ** 2 for name in names)
            row.extend(b[name] ** 3 for name in names)
            factors.append(row)
    return torch.tensor(factors, dtype=torch.float64)


def seed_result(seed: int, batches: Sequence[int] = DEFAULT_BATCHES,
                durations: Sequence[int] = DEFAULT_DURATIONS,
                repetitions: int = DEFAULT_REPETITIONS,
                training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> SeedResult:
    rows, errors, regime, regime_se = [], [], [], []
    statistic_names = None
    selected_training = _training_scale() if training is None else training
    for batch in batches:
        for duration in durations:
            result = observe(batch, duration, seed, repetitions, selected_training)
            current_names, values, current_errors = _statistics(result.estimates)
            if statistic_names is None:
                statistic_names = current_names
            elif current_names != statistic_names:
                raise RuntimeError("physical optimizer groups changed across the batch-duration grid")
            rows.append(values)
            errors.append(current_errors)
            regime.append(result.regime)
            regime_se.append(result.regime_se)
    assert statistic_names is not None
    group_names = tuple(name.removeprefix("force[").removesuffix("]")
                        for name in statistic_names if name.startswith("force["))
    factors = _scale_factors(group_names, batches, durations, selected_training)
    normalized = torch.stack(rows) / factors
    normalized_errors = torch.stack(errors) / factors.abs()
    slopes, slope_se = fit_axes(normalized, normalized_errors, repetitions - 1,
                                batches, durations, statistic_names)
    return SeedResult(statistic_names, slopes, slope_se, torch.stack(regime),
                      torch.stack(regime_se), repetitions - 1)
