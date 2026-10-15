"""Prospective two-moment validation protocol; it does not validate the rule.

Pre-registration (frozen before a GPU run): budgets are ``(B, D) = (8,256),
(16,512), (32,1024), (64,2048)`` at matched ``s = k B / D``; calibration
seeds are 100--123 and held-out seeds are 200--223.  Per physical parameter
group we fit log--log budget slopes of force/a², trace-normalised joint
noise/(D a²), second-moment forcing/b², and the skew diagnostic.  Seed-paired
95% t intervals are compared with a two-sided margin frozen as the 95th
percentile of the calibration-null absolute slopes.  A group is ``conditional``
when every interval is inside the margin, ``falsified`` when one interval is
outside it, and ``unresolved`` when an interval crosses either a margin or an
A/(sigma/sqrt(D or B)) regime boundary.  Constants may not be changed using
held-out results.  The later GPU run uses the MLP and transformer factories in
``tensor_engine.model_zoo`` at the same budgets, three seeds, and float32; its
results are not produced here.

The default CLI is deliberately a small CPU calibration/power check.  Gradient
samples below have a known law, but optimizer construction and every trajectory
step use the shipped derivation, parameterisation, GraphModel grouping, and
EngineOptimizer path.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

import torch

from tensor_engine import ADAM, Mono, TrainingScale, derive_for, parameterize
from tensor_engine.model_zoo.models import mlp
from tensor_engine.torch_model import GraphModel, Shape, param_groups
from tensor_engine.torch_optim import EngineOptimizer

BUDGETS = ((8, 256), (16, 512), (32, 1024), (64, 2048))
CALIBRATION_SEEDS = tuple(range(100, 124))
HELD_OUT_SEEDS = tuple(range(200, 224))


@dataclass(frozen=True)
class Estimates:
    force: torch.Tensor
    noise: torch.Tensor
    joint_noise: torch.Tensor
    forcing: torch.Tensor
    skew: torch.Tensor
    force_se: torch.Tensor
    noise_se: torch.Tensor


@dataclass(frozen=True)
class Calibration:
    margin: float
    false_alarm_rate: float
    power: float
    skew_power: float


@dataclass(frozen=True)
class Decision:
    status: str
    slopes: torch.Tensor
    intervals: torch.Tensor


def decide(paired_slopes: torch.Tensor, margin: float, regime_crosses: bool = False) -> Decision:
    """Apply the frozen rule to seeds x statistics for one physical group."""
    if paired_slopes.ndim != 2 or paired_slopes.shape[0] < 2:
        raise ValueError("paired slopes must have (at least two seeds, statistics)")
    mean = paired_slopes.mean(0)
    radius = 1.96 * paired_slopes.std(0, unbiased=True) / math.sqrt(paired_slopes.shape[0])
    intervals = torch.stack((mean - radius, mean + radius), dim=-1)
    outside = (intervals[:, 0] > margin) | (intervals[:, 1] < -margin)
    inside = (intervals[:, 0] >= -margin) & (intervals[:, 1] <= margin)
    status = "unresolved" if regime_crosses else "falsified" if outside.any() else \
        "conditional" if inside.all() else "unresolved"
    return Decision(status, mean, intervals)


def _training_scale() -> TrainingScale:
    """The only protocol function that states the rule read by parameterize."""
    return TrainingScale(
        mean_gradient=Mono.of(tokens="-1/2"),
        token_noise=Mono(),
        axis_ranges=(),
    )


def shipped_path(batch: int, duration: int) -> tuple[GraphModel, EngineOptimizer, dict[str, dict]]:
    """Build one budget through the public rule and shipped torch execution path."""
    graph = mlp(depth=1, biases=False)
    derivation = derive_for(graph, ADAM)
    rules = parameterize(derivation, ADAM, training=_training_scale())
    ratios = {"width": 1.0, "batch": batch / BUDGETS[0][0], "tokens": duration / BUDGETS[0][1]}
    model = GraphModel(graph, derivation, rules, Shape({"in": 3, "hidden": 4, "out": 2}, ratios, {}))
    groups = param_groups(model, 1e-2, 1e-8, optimizer=ADAM)
    optimizer = EngineOptimizer(groups)
    rendered = {}
    for group in groups:
        name = group["name"].rsplit("__", 1)[0]
        rule = rules[name]
        rendered[group["name"]] = {
            "lr": 1e-2 * rule.lr.value(ratios),
            "eps": 1e-8 * rule.eps.value(ratios),
            "betas": tuple(1 - (1 - beta) * factor.value(ratios) for beta, factor in
                           zip((0.9, 0.99), (rule.one_minus_beta1, rule.one_minus_beta2))),
        }
    return model, optimizer, rendered


def estimate(half1: torch.Tensor, half2: torch.Tensor, independent: torch.Tensor,
             batch: int) -> Estimates:
    """Estimate group moments from repetitions x groups x coordinates of batch means."""
    if half1.shape != half2.shape or half1.shape != independent.shape or half1.ndim != 3:
        raise ValueError("moment samples must have equal (repetition, group, coordinate) shapes")
    full = (half1 + half2) / 2
    difference = (half1 - half2) / 2
    force_samples = (full * independent).mean(dim=-1)
    noise_coordinate = batch * difference.square()
    noise_samples = noise_coordinate.mean(dim=-1)
    group_projection = difference.mean(dim=-1) * math.sqrt(difference.shape[-1])
    joint = batch * torch.einsum("rg,rh->rgh", group_projection, group_projection)
    forcing = (full * independent + noise_coordinate / batch).mean(dim=(0, -1))
    scale = (noise_samples.mean(dim=0) / batch).clamp_min(torch.finfo(full.dtype).tiny).sqrt()
    skew = (difference.square() * (full - independent)).mean(dim=(0, -1)) / scale.pow(3)
    n = half1.shape[0]
    return Estimates(
        force_samples.mean(0), noise_samples.mean(0), joint.mean(0), forcing, skew,
        force_samples.std(0, unbiased=True) / math.sqrt(n),
        noise_samples.std(0, unbiased=True) / math.sqrt(n),
    )


def synthetic_samples(batch: int, duration: int, seed: int, repetitions: int = 1024,
                      planted: bool = False, skewed: bool = False,
                      groups: int = 2, coordinates: int = 8) -> tuple[torch.Tensor, ...]:
    """Known per-token law: A=D^-1/2 (or D^-0.3), sigma=1, optional centred exponential noise."""
    generator = torch.Generator().manual_seed(seed)
    exponent = -0.3 if planted else -0.5
    mean = 4 * duration ** exponent

    def means(size: int) -> torch.Tensor:
        shape = (repetitions, groups, size, coordinates)
        if skewed:
            noise = torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
        else:
            noise = torch.randn(shape, dtype=torch.float64, generator=generator)
        return mean + noise.mean(dim=2)

    return means(batch // 2), means(batch // 2), means(batch)


def _slopes(seed: int, planted: bool = False, skewed: bool = False) -> torch.Tensor:
    values = []
    for batch, duration in BUDGETS:
        model, optimizer, _ = shipped_path(batch, duration)
        samples = synthetic_samples(batch, duration, seed, planted=planted, skewed=skewed)
        moments = estimate(*samples, batch)
        # Exercise the optimizer on the same physical groups; the synthetic law supplies their gradients.
        for group, value in zip(optimizer.param_groups, samples[0][0]):
            parameter = group["params"][0]
            parameter.grad = value.mean().to(parameter).expand_as(parameter).clone()
        optimizer.step()
        # Always test the pre-registered A~D^-1/2 law; ``planted`` changes data, not the null.
        a2 = 16 / duration
        b2 = max(16 / duration, 1 / batch)
        positive_force = moments.force.clamp_min(torch.finfo(moments.force.dtype).tiny)
        values.append(torch.stack((positive_force / a2,
                                   moments.joint_noise.diagonal() / (duration * a2),
                                   moments.forcing / b2,
                                   moments.skew.abs().clamp_min(1e-12))))
        del model
    y = torch.stack(values).log()
    x = torch.tensor([duration for _, duration in BUDGETS], dtype=torch.float64).log()
    return ((x - x.mean())[:, None, None] * (y - y.mean(0))).sum(0) / (x - x.mean()).square().sum()


def calibrate(calibration_seeds=CALIBRATION_SEEDS, held_out_seeds=HELD_OUT_SEEDS) -> Calibration:
    null_cal = torch.stack([_slopes(seed) for seed in calibration_seeds])
    margin = float(torch.quantile(null_cal[:, :3].abs().amax(dim=(1, 2)), 0.95))
    null_test = torch.stack([_slopes(seed) for seed in held_out_seeds])
    planted = torch.stack([_slopes(seed, planted=True) for seed in held_out_seeds])
    skewed = torch.stack([_slopes(seed, skewed=True) for seed in held_out_seeds])
    return Calibration(margin, float((null_test[:, :3].abs() > margin).any(dim=(1, 2)).double().mean()),
                       float((planted[:, 0].abs() > margin).any(1).double().mean()),
                       float((skewed[:, 3].abs() > margin).any(1).double().mean()))


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU calibration and power check for the two-moment protocol")
    parser.add_argument("--seeds", type=int, default=4, help="seeds from each frozen split (default: 4)")
    args = parser.parse_args()
    result = calibrate(CALIBRATION_SEEDS[:args.seeds], HELD_OUT_SEEDS[:args.seeds])
    print(result)


if __name__ == "__main__":
    main()
