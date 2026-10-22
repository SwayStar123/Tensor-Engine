"""Deterministic infinite-width kernels and full-batch SGD dynamics.

This module deliberately implements the closed, lazy (linearised) part of the TP
recursion.  It does not pretend that feature-learning SGD or entrywise Adam is
closed by two-time kernels; :class:`KernelDynamics` rejects those requests.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class LayerKernel:
    """Forward covariance, derivative covariance, and tangent kernel at one layer."""

    covariance: torch.Tensor
    derivative: torch.Tensor
    tangent: torch.Tensor


@dataclass(frozen=True)
class KernelTrace:
    """Outputs and causal output responses for a kernel-gradient run."""

    outputs: torch.Tensor
    responses: torch.Tensor
    layers: tuple[LayerKernel, ...]


def _gaussian_moments(covariance: torch.Tensor, fn: Callable[[torch.Tensor], torch.Tensor],
                      derivative: Callable[[torch.Tensor], torch.Tensor], quadrature: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise Gaussian expectations by deterministic Gauss--Hermite quadrature."""
    if quadrature < 2:
        raise ValueError("quadrature must be at least 2")
    nodes, weights = np.polynomial.hermite.hermgauss(quadrature)
    z = torch.as_tensor(nodes * np.sqrt(2), dtype=covariance.dtype, device=covariance.device)
    w = torch.as_tensor(weights / np.sqrt(np.pi), dtype=covariance.dtype, device=covariance.device)
    z1, z2 = torch.meshgrid(z, z, indexing="ij")
    ww = w[:, None] * w[None, :]
    n = covariance.shape[0]
    out = torch.empty_like(covariance)
    dout = torch.empty_like(covariance)
    for i in range(n):
        vi = covariance[i, i].clamp_min(0)
        for j in range(i + 1):
            vj = covariance[j, j].clamp_min(0)
            scale_i = vi.sqrt()
            x = scale_i * z1
            if float(vi) == 0:
                y = vj.sqrt() * z2
            else:
                regression = covariance[i, j] / scale_i
                residual = (vj - regression.square()).clamp_min(0).sqrt()
                y = regression * z1 + residual * z2
            value = (ww * fn(x) * fn(y)).sum()
            dvalue = (ww * derivative(x) * derivative(y)).sum()
            out[i, j] = out[j, i] = value
            dout[i, j] = dout[j, i] = dvalue
    return out, dout


def mlp_kernels(inputs: torch.Tensor, depth: int, activation: Callable[[torch.Tensor], torch.Tensor],
                derivative: Callable[[torch.Tensor], torch.Tensor], *, quadrature: int = 32,
                residual_scale: float | None = None) -> tuple[LayerKernel, ...]:
    """Return NNGP and NTK kernels for a bias-free infinite-width MLP.

    ``residual_scale`` changes each layer to ``x + residual_scale * W activation(x)``;
    otherwise layers are composed conventionally. Inputs are rows and the input
    covariance uses the fan-in normalisation.
    """
    if inputs.ndim != 2:
        raise ValueError(f"inputs must have shape (batch, features), got {tuple(inputs.shape)}")
    if depth < 0:
        raise ValueError(f"depth must be nonnegative, got {depth}")
    covariance = inputs @ inputs.T / inputs.shape[1]
    tangent = covariance.clone()
    layers = [LayerKernel(covariance.clone(), torch.ones_like(covariance), tangent.clone())]
    for _ in range(depth):
        branch, dot = _gaussian_moments(covariance, activation, derivative, quadrature)
        if residual_scale is None:
            covariance = branch
            tangent = branch + dot * tangent
        else:
            scale2 = residual_scale ** 2
            covariance = covariance + scale2 * branch
            tangent = tangent + scale2 * (branch + dot * tangent)
        layers.append(LayerKernel(covariance.clone(), dot, tangent.clone()))
    return tuple(layers)


class KernelDynamics:
    """Linearised infinite-width full-batch SGD, with exact causal responses."""

    def __init__(self, layers: tuple[LayerKernel, ...], learning_rate: float, *, optimizer: str = "sgd",
                 feature_learning: bool = False):
        if optimizer != "sgd":
            raise NotImplementedError(
                f"kernel dynamics for optimizer {optimizer!r} is not closed: entrywise state needs the joint "
                "law of each batch-gradient coordinate")
        if feature_learning:
            raise NotImplementedError(
                "feature-learning SGD is not closed by the static NTK; it needs two-time field kernels and responses")
        if not layers:
            raise ValueError("layers must not be empty")
        self.layers = layers
        self.learning_rate = learning_rate

    def squared_loss(self, initial: torch.Tensor, targets: torch.Tensor, steps: int) -> KernelTrace:
        """Run mean squared-loss SGD for ``steps`` and record R(t,s)."""
        if initial.shape != targets.shape or initial.ndim != 1:
            raise ValueError("initial and targets must be flat batch-sized vectors")
        if steps < 0:
            raise ValueError(f"steps must be nonnegative, got {steps}")
        batch = initial.numel()
        theta = self.layers[-1].tangent
        transition = torch.eye(batch, dtype=theta.dtype, device=theta.device) - self.learning_rate * theta / batch
        outputs = [initial.clone()]
        for _ in range(steps):
            outputs.append(targets + transition @ (outputs[-1] - targets))
        responses = torch.zeros(steps + 1, steps, batch, batch, dtype=theta.dtype, device=theta.device)
        power = torch.eye(batch, dtype=theta.dtype, device=theta.device)
        impulse = -self.learning_rate * theta / batch
        for lag in range(steps):
            block = power @ impulse
            for s in range(steps - lag):
                responses[s + lag + 1, s] = block
            power = transition @ power
        return KernelTrace(torch.stack(outputs), responses, self.layers)
