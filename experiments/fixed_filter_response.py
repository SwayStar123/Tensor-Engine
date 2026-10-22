"""`g1,g2`: independent half-batch gradients; `m=(g1+g2)/2`; `d=(g1-g2)/2`; `m'`: independent full-batch gradient; `B`: full batch size; `sigma`: token-noise SD; `s_B=sigma/sqrt(B)`; `kappa3`: standardized token third cumulant."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from experiments.two_moment_protocol import _gradients, shipped_path

BATCHES = (4, 8, 16, 32)
HAC_LAG = 64


def split_skew(g1: torch.Tensor, g2: torch.Tensor, independent: torch.Tensor) -> torch.Tensor:
    """Mean numerator of the split-batch skew diagnostic."""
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


def integrated_covariance(samples: torch.Tensor, max_lag: int = HAC_LAG) -> torch.Tensor:
    """Bartlett-HAC covariance, using the predeclared filter-scale lag by default."""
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


def _token_values(size: int, generator: torch.Generator, asymmetric: bool) -> torch.Tensor:
    if asymmetric:
        return torch.empty(size, dtype=torch.float64).exponential_(1, generator=generator) - 1
    return torch.randn(size, dtype=torch.float64, generator=generator)


def traced_split_skew(batch: int, seed: int, asymmetric: bool, repetitions: int = 1024) -> float:
    """Acquire all three gradient arms by backward passes at one shipped Adam model state."""
    if repetitions < 2:
        raise ValueError("split-skew estimation needs at least two repetitions")
    torch.manual_seed(seed)
    model, optimizer = shipped_path(batch, 32, reference=(BATCHES[0], 32))
    group_name = optimizer.param_groups[0]["name"]

    def gradient(values: torch.Tensor) -> torch.Tensor:
        x = torch.ones(len(values), 3, dtype=torch.float64)
        (prediction,), _ = model(None, inputs={"x": x})
        target = prediction.detach() - values[:, None]
        return _gradients(model, optimizer, x, target)[group_name]

    reference = gradient(torch.ones(1, dtype=torch.float64))
    scale = reference.norm()
    if not bool(torch.isfinite(scale)) or scale <= 0:
        raise RuntimeError(f"group {group_name}: backward produced no nonzero token-gradient direction")
    direction = reference / scale
    generator = torch.Generator().manual_seed(100_003 + seed)
    arms = [[], [], []]
    for _ in range(repetitions):
        for destination, size in zip(arms, (batch // 2, batch // 2, batch)):
            destination.append((gradient(_token_values(size, generator, asymmetric)) @ direction).unsqueeze(0))
    g1, g2, independent = (torch.stack(arm) for arm in arms)
    return float(normalized_split_skew(g1, g2, independent, batch, float(scale)))


@dataclass(frozen=True)
class ProcessEstimate:
    response: float
    integrated_covariance: float


def measure_process(batch: int, acquire: Callable[[int, float], torch.Tensor], force: float,
                    max_lag: int = HAC_LAG) -> ProcessEstimate:
    """Measure response and covariance from one stateful acquisition procedure."""
    positive = acquire(batch, force)
    negative = acquire(batch, -force)
    zero = acquire(batch, 0.0)
    return ProcessEstimate(float(response(positive, negative, force)),
                           float(integrated_covariance(zero, max_lag)))


def slopes(estimates: Sequence[ProcessEstimate], batches: Sequence[int] = BATCHES) -> torch.Tensor:
    if len(estimates) != len(batches):
        raise ValueError("estimates must contain exactly one point per batch")
    values = torch.tensor([[item.response, item.integrated_covariance] for item in estimates], dtype=torch.float64)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError("response and integrated covariance must be finite and positive")
    x = torch.tensor([math.log(value) for value in batches], dtype=torch.float64)
    design = torch.stack((torch.ones_like(x), x), dim=1)
    return (torch.linalg.pinv(design) @ values.log())[1]
