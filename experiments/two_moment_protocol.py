"""Run descriptive fixed-state two-moment validation experiments.

The fitted probes are rotation-blind scalars.  A nonzero observed slope is a
finite-grid descriptive result with no calibrated interpretation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch

from tensor_engine import ADAM, TrainingScale, derive_for, parameterize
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
    regime: torch.Tensor


@dataclass(frozen=True)
class Observation:
    estimates: Estimates
    half1: dict[str, torch.Tensor]
    half2: dict[str, torch.Tensor]
    independent: dict[str, torch.Tensor]
    observation_delta: torch.Tensor


@dataclass(frozen=True)
class SeedResult:
    statistic_names: tuple[str, ...]
    slopes: torch.Tensor
    regime: torch.Tensor


@dataclass(frozen=True)
class SlopeReport:
    """Across-seed mean slopes and observed min/max range; the range has no coverage meaning.

    A nonzero observed slope is a finite-grid descriptive result with no calibrated interpretation.
    """

    slopes: torch.Tensor
    uncalibrated_intervals: torch.Tensor


def summarize_slopes(paired_slopes: torch.Tensor) -> SlopeReport:
    """Summarize fitted slopes without coverage or decision semantics."""
    if paired_slopes.ndim != 3 or paired_slopes.shape[0] < 2 or paired_slopes.shape[-1] != 2:
        raise ValueError("paired slopes must have (at least two seeds, statistics, two axes)")
    mean = paired_slopes.mean(0)
    intervals = torch.stack((paired_slopes.amin(0), paired_slopes.amax(0)), dim=-1)
    return SlopeReport(mean, intervals)


def shipped_model(batch: int, duration: int,
                  training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                  reference: tuple[int, int] = (DEFAULT_BATCHES[0], DEFAULT_DURATIONS[0])) -> GraphModel:
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM,
                         training=TrainingScale.weak_force() if training is None else training)
    ratios = {"width": 1.0, "batch": batch / reference[0],
              "tokens": duration / reference[1]}
    return GraphModel(graph, derivation, rules, Shape({"in": 3, "hidden": 4, "out": 2}, ratios, {})).double()


def shipped_path(batch: int, duration: int,
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 reference: tuple[int, int] = (DEFAULT_BATCHES[0], DEFAULT_DURATIONS[0]),
                 ) -> tuple[GraphModel, EngineOptimizer]:
    model = shipped_model(batch, duration, training, reference)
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


def _tokens(size: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.stack([
        torch.randn(5, generator=generator, dtype=torch.float64)
        for _ in range(size)
    ])
    return tokens[:, :3], tokens[:, 3:]


def _batch(model: GraphModel, optimizer: EngineOptimizer, size: int,
           generator: torch.Generator) -> dict[str, torch.Tensor]:
    return _gradients(model, optimizer, *_tokens(size, generator))


def _stream(seed: int, stream: int, repetition: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed + 1_000_003 * stream + 10_000_019 * repetition)


def observe(batch: int, duration: int, seed: int, repetitions: int = DEFAULT_REPETITIONS,
            training: TrainingScale | Mapping[str, TrainingScale] | None = None,
            reference: tuple[int, int] = (DEFAULT_BATCHES[0], DEFAULT_DURATIONS[0])) -> Observation:
    """Train for D/B updates, then measure independent gradients without updating.

    `reference` is the (batch, duration) at which the scaling ratios equal one.
    """
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if duration <= 0:
        raise ValueError(f"duration {duration} must be positive")
    if duration % batch:
        raise ValueError(f"duration {duration} must be divisible by batch {batch}")
    if repetitions < 2:
        raise ValueError("fixed-state estimation needs at least two repetitions")
    torch.manual_seed(seed)
    model, optimizer = shipped_path(batch, duration, training, reference)
    train = _stream(seed, 0)
    for _ in range(duration // batch):
        _gradients(model, optimizer, *_tokens(batch, train))
        optimizer.step()
    after_flat = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    arms = [{}, {}, {}]
    for repetition in range(repetitions):
        for stream, (destination, size) in enumerate(zip(arms, (batch // 2, batch // 2, batch)), 1):
            values = _batch(model, optimizer, size, _stream(seed, stream, repetition))
            for name, value in values.items():
                destination.setdefault(name, []).append(value)
    half1, half2, independent = ({k: torch.stack(v) for k, v in arm.items()} for arm in arms)
    estimates = estimate(half1, half2, independent, batch, duration)
    after_observation = torch.cat([p.detach().flatten().clone() for p in model.parameters()])
    return Observation(estimates, half1, half2, independent, after_observation - after_flat)


def _validated_samples(*samples: Mapping[str, torch.Tensor]) -> tuple[str, ...]:
    keys = tuple(samples[0])
    if not keys:
        raise ValueError("moment samples must contain at least one physical optimizer group")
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
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if duration <= 0:
        raise ValueError(f"duration {duration} must be positive")
    keys = _validated_samples(half1, half2, independent)
    full = {k: (half1[k] + half2[k]) / 2 for k in keys}
    difference = {k: (half1[k] - half2[k]) / 2 for k in keys}
    force_samples = {k: (full[k] * independent[k]).mean(-1) for k in keys}
    noise_samples = {k: batch * difference[k].square().mean(-1) for k in keys}
    n = next(iter(half1.values())).shape[0]
    if n < 2:
        raise ValueError("moment estimation needs at least two repetitions")
    if any(value.shape[0] != n for sample in (half1, half2, independent) for value in sample.values()):
        raise ValueError("all physical groups must have the same repetition count")
    joint_samples = {(g, h): batch * difference[g].unsqueeze(2) * difference[h].unsqueeze(1)
                     for g in keys for h in keys}
    joint = {pair: samples.mean(0) for pair, samples in joint_samples.items()}
    forcing_samples = {k: (full[k] * independent[k] + difference[k].square()).mean(-1) for k in keys}
    skew_samples = {k: (difference[k].square() * (full[k] - independent[k])).mean(-1) for k in keys}

    # D F/N - 1 and B F/N - 1: force-to-noise ratio F/N scaled by the horizon (total duration, one
    # batch), minus one; positive means force beats noise over that horizon.
    ratios = {}
    for key in keys:
        noise_mean = noise_samples[key].mean()
        if noise_mean <= 0:
            raise ValueError(f"non-positive noise estimate for group {key}; regime contrast undefined")
        ratios[key] = force_samples[key].mean() / noise_mean
    regime = torch.stack([torch.stack([scale * ratios[key] - 1 for key in keys])
                          for scale in (duration, batch)])
    return Estimates({k: force_samples[k].mean() for k in keys},
                     {k: noise_samples[k].mean() for k in keys}, joint,
                     {k: forcing_samples[k].mean() for k in keys},
                     {k: skew_samples[k].mean() for k in keys},
                     regime)


def _statistics(estimates: Estimates) -> tuple[tuple[str, ...], torch.Tensor]:
    """Named scalar statistics; the joint-noise RMS has a positive finite-sample floor ~ sigma^2/sqrt(repetitions)."""
    names = tuple(estimates.force)
    entries = [(f"rotation_blind_force_rms_squared[{name}]", estimates.force[name]) for name in names]
    entries.extend((f"rotation_blind_joint_noise_rms[{left},{right}]",
                    torch.linalg.matrix_norm(estimates.joint_noise[(left, right)]) /
                    math.sqrt(estimates.joint_noise[(left, right)].numel()))
                   for left in names for right in names)
    entries.extend((f"rotation_blind_forcing_coordinate_mean[{name}]", estimates.forcing[name])
                   for name in names)
    entries.extend((f"skew_contrast[{name}]", estimates.skew_numerator[name]) for name in names)
    statistic_names = tuple(name for name, _ in entries)
    values = torch.stack(tuple(value for _, value in entries))
    if not torch.isfinite(values).all():
        failed = [name for name, value in entries if not torch.isfinite(value)]
        raise RuntimeError(f"non-finite fixed-state statistics: {failed}")
    return statistic_names, values


def fit_axes(values: torch.Tensor, batches: Sequence[int], durations: Sequence[int]) -> torch.Tensor:
    """Fit descriptive log exponents (one residual dof on the 2x2 grid); an unidentified sign yields NaNs."""
    design = torch.tensor([[1.0, math.log(b), math.log(d)] for b in batches for d in durations],
                          dtype=torch.float64)
    if (values.ndim not in (1, 2) or values.shape[0] != design.shape[0]
            or torch.linalg.matrix_rank(design) != 3):
        raise ValueError("values must cover a full-rank crossed batch-duration grid")
    columns = values.unsqueeze(1) if values.ndim == 1 else values
    identified = (torch.isfinite(columns) & (columns != 0)).all(0)
    identified &= (columns > 0).all(0) | (columns < 0).all(0)
    slopes = torch.full((columns.shape[1], 2), float("nan"), dtype=columns.dtype)
    inverse = torch.linalg.pinv(design)
    for index in range(columns.shape[1]):
        if not bool(identified[index]):
            continue
        slopes[index] = (inverse @ columns[:, index].abs().log())[1:]
    return slopes


def _scale_factors(names: Sequence[str], batches: Sequence[int], durations: Sequence[int],
                   training: TrainingScale | Mapping[str, TrainingScale]) -> torch.Tensor:
    scales = ({name: training for name in names} if isinstance(training, TrainingScale) else dict(training))
    if set(scales) != set(names):
        raise ValueError("training scales must exactly match physical optimizer groups")
    factors = []
    for batch in batches:
        for duration in durations:
            ratios = {"batch": batch / batches[0], "tokens": duration / durations[0]}
            a, b = {}, {}
            for name in names:
                mono_a, mono_b, _, error = scales[name].moments()
                if error is not None:
                    raise ValueError(f"group {name}: {error}")
                a[name], b[name] = mono_a.value(ratios), mono_b.value(ratios)
            sigma = {name: scales[name].token_noise.value(ratios) for name in names}
            # Force is quadratic in the stated first-moment scale a.
            row = [a[name] ** 2 for name in names]
            # Joint noise is bilinear in the groups' stated token-noise scales.
            row.extend(sigma[left] * sigma[right]
                       for left in names for right in names)
            # Second-moment forcing is quadratic in the stated root scale b.
            row.extend(b[name] ** 2 for name in names)
            # Raw skew is the token-noise third cumulant divided by B squared.
            row.extend(sigma[name] ** 3 / (batch / batches[0]) ** 2 for name in names)
            factors.append(row)
    return torch.tensor(factors, dtype=torch.float64)


def seed_result(seed: int, batches: Sequence[int] = DEFAULT_BATCHES,
                durations: Sequence[int] = DEFAULT_DURATIONS,
                repetitions: int = DEFAULT_REPETITIONS,
                training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> SeedResult:
    """Fit one seed's normalized slopes.

    At the default repetitions most skew contrasts have mixed signs, so their slopes are NaN.
    """
    rows, regime = [], []
    statistic_names = group_names = None
    selected_training = TrainingScale.weak_force() if training is None else training
    for batch in batches:
        for duration in durations:
            result = observe(batch, duration, seed, repetitions, selected_training,
                             (batches[0], durations[0]))
            current_names, values = _statistics(result.estimates)
            current_groups = tuple(result.estimates.force)
            if statistic_names is None:
                statistic_names, group_names = current_names, current_groups
            elif (current_names, current_groups) != (statistic_names, group_names):
                raise RuntimeError("physical optimizer groups changed across the batch-duration grid")
            rows.append(values)
            regime.append(result.estimates.regime)
    if statistic_names is None or group_names is None:
        raise ValueError("batches and durations must be non-empty")
    factors = _scale_factors(group_names, batches, durations, selected_training)
    normalized = torch.stack(rows) / factors
    slopes = fit_axes(normalized, batches, durations)
    return SeedResult(statistic_names, slopes, torch.stack(regime))
