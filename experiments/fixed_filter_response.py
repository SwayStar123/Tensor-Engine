"""Measure fixed-filter response, long-run covariance, and split-batch skew.

For independent half-batch gradients g1,g2 and full-batch gradient m', m=(g1+g2)/2, d=(g1-g2)/2, B is batch size, sigma is token-noise SD, s_B=sigma/sqrt(B), and kappa3 is token-noise standardized third cumulant, so the diagnostic is E[d^2(m-m')]/s_B^3=kappa3/sqrt(B).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch

from experiments.two_moment_protocol import shipped_path
from tensor_engine import ADAM, MUON
from tensor_engine.torch_optim import EngineOptimizer

BATCHES = (4, 8, 16, 32)
SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class FilterEstimate:
    skew: float
    response: float
    integrated_covariance: float


def split_skew(g1: torch.Tensor, g2: torch.Tensor, independent: torch.Tensor) -> torch.Tensor:
    """Return the coordinate-and-repetition mean of the normalized split-batch diagnostic."""
    if g1.shape != g2.shape or g1.shape != independent.shape or g1.ndim != 2:
        raise ValueError("g1, g2, and independent must have equal (repetition, coordinate) shapes")
    mean = (g1 + g2) / 2
    difference = (g1 - g2) / 2
    return (difference.square() * (mean - independent)).mean()


def normalized_split_skew(g1: torch.Tensor, g2: torch.Tensor, independent: torch.Tensor,
                          batch: int, token_sd: float = 1.0) -> torch.Tensor:
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if token_sd <= 0:
        raise ValueError("token_sd must be positive")
    return split_skew(g1, g2, independent) / (token_sd / math.sqrt(batch)) ** 3


def integrated_covariance(samples: torch.Tensor, max_lag: int) -> torch.Tensor:
    """Bartlett-HAC integrated covariance of a stationary scalar or coordinate series."""
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[0] < 3:
        raise ValueError("samples must have (at least three times, coordinates) shape")
    if not 0 <= max_lag < samples.shape[0]:
        raise ValueError("max_lag must be between zero and the number of times minus one")
    centred = samples - samples.mean(0)
    result = centred.square().mean(0)
    for lag in range(1, max_lag + 1):
        covariance = (centred[lag:] * centred[:-lag]).mean(0)
        result = result + 2 * (1 - lag / (max_lag + 1)) * covariance
    return result.mean()


def response(positive: torch.Tensor, negative: torch.Tensor, force: float) -> torch.Tensor:
    """Central-difference stationary mean response to a scalar gradient force."""
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive and negative updates must have equal (time, coordinate) shapes")
    if force <= 0:
        raise ValueError("force must be positive")
    return (positive.mean() - negative.mean()) / (2 * force)


def _tokens(batch: int, coordinates: int, generator: torch.Generator,
            asymmetric: bool) -> torch.Tensor:
    shape = (batch, coordinates)
    if asymmetric:
        return torch.empty(shape, dtype=torch.float64).exponential_(1, generator=generator) - 1
    return torch.randn(shape, dtype=torch.float64, generator=generator)


def _matrix_group(batch: int, optimizer_descriptor) -> tuple[torch.nn.Parameter, dict]:
    # Trace and parameterize the controlled model through the existing supported Adam path.  The
    # measured transform is then installed explicitly because fixed-filter response is precisely
    # the coefficient that prevents parameterization of underived transforms such as Muon.
    model, rendered = shipped_path(batch, 32, reference=(BATCHES[0], 32))
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    candidates = [(parameter, group) for group in rendered.param_groups for parameter in group["params"]
                  if parameter.ndim == 2]
    if not candidates:
        raise RuntimeError("traced model has no matrix parameter for fixed-filter measurement")
    parameter, _ = candidates[0]
    group = dict(params=[parameter], name=names[id(parameter)], lr=1.0,
                 eps=1e-8 / math.sqrt(batch / BATCHES[0]),
                 transform=optimizer_descriptor.transform, out_ndim=1)
    return parameter, group


def _updates(batch: int, seed: int, optimizer_descriptor, force: float, steps: int,
             burnin: int, asymmetric: bool = False) -> torch.Tensor:
    parameter, group = _matrix_group(batch, optimizer_descriptor)
    optimizer = EngineOptimizer([group], betas=(0.9, 0.99), momentum=0.9)
    generator = torch.Generator().manual_seed(seed)
    result = []
    for index in range(burnin + steps):
        gradient = _tokens(batch, parameter.numel(), generator, asymmetric).mean(0).reshape_as(parameter)
        parameter.grad = gradient + force
        before = parameter.detach().clone()
        optimizer.step()
        update = (before - parameter.detach()).flatten()
        parameter.data.copy_(before)
        if index >= burnin:
            result.append(update)
    return torch.stack(result)


def measure(batch: int, seed: int, optimizer_descriptor=ADAM, steps: int = 512,
            burnin: int = 128, repetitions: int = 1024) -> FilterEstimate:
    """Measure one B/seed point through a traced model and the shipped EngineOptimizer."""
    generator = torch.Generator().manual_seed(100_003 + seed)
    coordinates = 16
    arms = [_tokens(batch // 2 if arm < 2 else batch, coordinates, generator, True).mean(0)
            for _ in range(repetitions) for arm in range(3)]
    g1 = torch.stack(arms[0::3])
    g2 = torch.stack(arms[1::3])
    independent = torch.stack(arms[2::3])
    skew = normalized_split_skew(g1, g2, independent, batch)
    force = 0.15 / math.sqrt(batch)
    positive = _updates(batch, seed, optimizer_descriptor, force, steps, burnin)
    negative = _updates(batch, seed, optimizer_descriptor, -force, steps, burnin)
    zero = _updates(batch, seed + 10_000, optimizer_descriptor, 0.0, steps, burnin)
    return FilterEstimate(float(skew), float(response(positive, negative, force)),
                          float(integrated_covariance(zero, min(16, steps // 4))))


def slopes(estimates: Sequence[FilterEstimate], batches: Sequence[int] = BATCHES) -> torch.Tensor:
    """Fit B exponents for skew, response, and integrated covariance at a single seed."""
    if len(estimates) != len(batches):
        raise ValueError("estimates must contain exactly one point per batch")
    values = torch.tensor([[item.skew, item.response, item.integrated_covariance] for item in estimates],
                          dtype=torch.float64)
    if not torch.isfinite(values).all() or (values == 0).any():
        raise ValueError("skew, response, and integrated covariance must be finite and nonzero")
    if (values[:, 0].sign() != values[0, 0].sign()).any():
        raise ValueError("skew must retain one sign across the batch grid")
    if (values[:, 1:] <= 0).any():
        raise ValueError("response and integrated covariance must be positive across the batch grid")
    # A one-axis fit is the ordinary least-squares log slope.
    x = torch.tensor([math.log(value) for value in batches], dtype=torch.float64)
    design = torch.stack((torch.ones_like(x), x), dim=1)
    return (torch.linalg.pinv(design) @ values.abs().log())[1]


def run(steps: int = 512, burnin: int = 128, repetitions: int = 1024) -> dict[str, torch.Tensor]:
    """Run four batch sizes and three paired seeds for Adam and fixed-filter Muon."""
    output = {}
    for name, descriptor in (("adam", ADAM), ("muon", MUON)):
        rows = []
        for seed in SEEDS:
            estimates = [measure(batch, seed, descriptor, steps, burnin, repetitions)
                         for batch in BATCHES]
            rows.append(slopes(estimates))
        output[name] = torch.stack(rows)
    return output


if __name__ == "__main__":
    for optimizer, values in run().items():
        print(optimizer, "skew/response/covariance slopes", values.mean(0).tolist(),
              "seed range", torch.stack((values.amin(0), values.amax(0)), dim=1).tolist())
