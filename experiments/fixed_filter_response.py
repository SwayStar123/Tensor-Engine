"""Scalar split-skew and stationary-process calibration estimators."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from experiments.two_moment_protocol import shipped_model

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
    """Return E[d²(m-m')]/s_B³: m=(g1+g2)/2, d=(g1-g2)/2, m' is independent, B=batch, s_B=token_sd/√B."""
    if batch < 2 or batch % 2:
        raise ValueError(f"batch {batch} must be a positive even integer")
    if token_sd <= 0:
        raise ValueError("token_sd must be positive")
    return split_skew(g1, g2, independent) / (token_sd / math.sqrt(batch)) ** 3


def integrated_covariance(samples: torch.Tensor, max_lag: int = HAC_LAG) -> torch.Tensor:
    """Biased autocovariances with a Bartlett window."""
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
    if positive.shape != negative.shape or positive.ndim != 2:
        raise ValueError("positive and negative updates must have equal (time, coordinate) shapes")
    if force <= 0:
        raise ValueError("force must be positive")
    return (positive.mean() - negative.mean()) / (2 * force)


def traced_projections(batch: int, seed: int,
                       token_batches: Sequence[torch.Tensor]) -> torch.Tensor:
    torch.manual_seed(seed)
    model = shipped_model(batch, 32, reference=(BATCHES[0], 32))

    def gradient(values: torch.Tensor) -> torch.Tensor:
        x = torch.ones(len(values), 3, dtype=torch.float64)
        (prediction,), _ = model(None, inputs={"x": x})
        target = prediction.detach() - values[:, None]
        model.zero_grad()
        (prediction,), _ = model(None, inputs={"x": x})
        (prediction - target).square().mean().backward()
        missing = [name for name, parameter in model.named_parameters() if parameter.grad is None]
        if missing:
            raise RuntimeError(f"backward produced no gradient for parameters {missing}")
        return torch.cat([parameter.grad.detach().flatten().clone() for parameter in model.parameters()])

    reference = gradient(torch.ones(1, dtype=torch.float64))
    scale = reference.norm()
    if not bool(torch.isfinite(scale)) or scale <= 0:
        raise RuntimeError("backward produced no nonzero token-gradient direction")
    direction = reference / scale
    return torch.stack([gradient(values) @ direction / scale for values in token_batches])


@dataclass(frozen=True)
class ProcessEstimate:
    response: float
    integrated_covariance: float


def measure_process(batch: int, acquire: Callable[[int, float], torch.Tensor], force: float,
                    max_lag: int = HAC_LAG) -> ProcessEstimate:
    positive = acquire(batch, force)
    negative = acquire(batch, -force)
    zero = acquire(batch, 0.0)
    return ProcessEstimate(float(response(positive, negative, force)),
                           float(integrated_covariance(zero, max_lag)))


def slopes(estimates: Sequence[ProcessEstimate], batches: Sequence[int] = BATCHES) -> torch.Tensor:
    if len(estimates) != len(batches):
        raise ValueError("estimates must contain exactly one point per batch")
    if len(batches) < 2:
        raise ValueError("batch grid must contain at least two distinct points")
    batch_values = torch.as_tensor(batches, dtype=torch.float64)
    if not torch.isfinite(batch_values).all() or (batch_values <= 0).any():
        raise ValueError("batch sizes must be finite and positive")
    if torch.unique(batch_values).numel() < 2:
        raise ValueError("batch grid must contain at least two distinct points")
    values = torch.tensor([[item.response, item.integrated_covariance] for item in estimates], dtype=torch.float64)
    if not torch.isfinite(values).all() or (values <= 0).any():
        raise ValueError("response and integrated covariance must be finite and positive")
    x = batch_values.log()
    design = torch.stack((torch.ones_like(x), x), dim=1)
    if int(torch.linalg.matrix_rank(design)) != design.shape[1]:
        raise ValueError("batch grid produces a rank-deficient slope regression")
    return (torch.linalg.pinv(design) @ values.log())[1]
