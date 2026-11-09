"""The closed form: heavy-ball SGD's exact expected loss and optimal learning rate on the quadratic."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from experiments.fuzz.optimum import Optimum, base_centre, optimum
from experiments.fuzz.quadratic import (Condition, Measure, Quadratic, Rendered, exponent_along, layout, path,
                                        render, variable, warm_steps)
from tensor_engine import Mono
from tensor_engine.calculus import Chain
from tensor_engine.torch_optim import EngineOptimizer


def _heavy_ball(rendered: Rendered, quad: Quadratic) -> None:
    """Raise unless the group's executed step is the closed form's: m <- beta m + g, W <- W - lr m."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]
    generator = torch.Generator().manual_seed(1)
    expected = torch.randn((1, *quad.shape), generator=generator, dtype=torch.float64)
    p = expected.clone().requires_grad_(True)
    group = rendered.group
    optimizer = EngineOptimizer([{**group, "params": [p], **layout(group["transform"].entrywise, quad, 1)}])
    m = torch.zeros_like(expected)
    for _ in range(3):
        p.grad = torch.randn(expected.shape, generator=generator, dtype=torch.float64)
        optimizer.step()
        m = beta * m + p.grad
        expected = expected - lr * m
    if not torch.allclose(p.detach(), expected, rtol=1e-10, atol=1e-12):
        raise ValueError(f"the closed form is heavy ball; {rendered.group['transform'].name}'s executed step is not")


def _propagate(a, noise, steps: int):
    """``a**steps`` and the noise the steps add (the sum of ``a**j noise a**j.T``, ``j < steps``), by binary powers."""
    power, noise_sum = np.broadcast_to(np.eye(2), a.shape), np.zeros(a.shape)
    block, block_noise = a, np.broadcast_to(noise, a.shape)
    while steps:
        if steps & 1:
            power, noise_sum = block @ power, block_noise + block @ noise_sum @ block.transpose(0, 2, 1)
        steps >>= 1
        if steps:
            block, block_noise = block @ block, block_noise + block @ block_noise @ block.transpose(0, 2, 1)
    return power, noise_sum


def exact_loss(quad: Quadratic, condition: Condition, base: Condition, lr: float, beta: float) -> float:
    """E L_K / L_0 of heavy ball (m <- beta m + g, W <- W - lr m) by the exact second-moment recursion of the linear
    system (exact for any noise law of variance sigma^2 / B per entry), m warmed at W_0 for `warm_steps` steps."""
    tokens_ratio = condition.tokens / base.tokens
    h = quad.curvature(tokens_ratio).flatten().numpy()
    offset2 = (quad.offset(tokens_ratio) ** 2).reshape(quad.n, -1).sum(1).numpy()
    columns = 1 if quad.vector else quad.n
    a = np.stack([np.stack([1 - lr * h, np.full_like(h, -lr * beta)], -1),
                  np.stack([h, np.full_like(h, beta)], -1)], -2)       # (n, 2, 2): one eigen-direction each
    noise = np.outer([-lr, 1.0], [-lr, 1.0]) / condition.batch
    warm = beta ** warm_steps(quad, (beta,))
    mean = np.stack([np.ones_like(h), h * (1 - warm) / (1 - beta)], -1)
    cov = np.zeros((len(h), 2, 2))
    cov[:, 1, 1] = (1 - warm ** 2) / (1 - beta ** 2) / condition.batch
    with np.errstate(over="ignore", invalid="ignore"):      # a diverging lr: its loss is inf
        power, noise_sum = _propagate(a, noise, condition.steps)
        mean = np.einsum("nij,nj->ni", power, mean)
        cov = power @ cov @ power.transpose(0, 2, 1) + noise_sum
        total = float((h * (mean[:, 0] ** 2 * offset2 + columns * cov[:, 0, 0])).sum()) / 2
    return total / (float((h * offset2).sum()) / 2) if math.isfinite(total) else math.inf


def _hyper(rendered: Rendered, quantity: str, m: float, lr_log2: float) -> tuple[float, float]:
    """Heavy ball's (lr, beta) with ``quantity`` ("lr" or "one_minus_beta1") times 2^m and lr times 2^lr_log2."""
    lr, beta = rendered.group["lr"] * 2.0 ** lr_log2, rendered.group["betas"][0]
    if quantity == "lr":
        return lr * 2.0 ** m, beta
    if quantity != "one_minus_beta1":
        raise ValueError(f"the closed form scales lr or one_minus_beta1, not {quantity}")
    return lr, 1 - (1 - beta) * 2.0 ** m


def _log_loss(quad: Quadratic, condition: Condition, base: Condition, lr: float, beta: float) -> float:
    return math.log(exact_loss(quad, condition, base, lr, beta)) if 0 <= beta < 1 else math.inf


def exact_measure(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition, quantity: str = "lr",
                  lr_log2: float = 0.0) -> Measure:
    """`measured`'s infinite-seed limit for heavy ball: the closed form at each grid point (one column)."""
    def measure(grid):
        return np.exp([[_log_loss(quad, condition, base, *_hyper(rendered, quantity, m, lr_log2))] for m in grid])

    return measure


def exact_optimum(quad: Quadratic, condition: Condition, base: Condition, rendered: Rendered, quantity: str = "lr",
                  lr_log2: float = 0.0) -> float:
    """log2 of the exact optimal multiplier of ``quantity`` on the rendered heavy-ball group."""
    def loss(m):
        return _log_loss(quad, condition, base, *_hyper(rendered, quantity, m, lr_log2))

    grid = np.arange(-20.0, 10.01, 0.5)
    i = int(np.argmin([loss(m) for m in grid]))
    if i in (0, len(grid) - 1):
        raise ValueError("exact optimum outside the search range")
    return float(minimize_scalar(loss, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                 options={"xatol": 1e-6}).x)


def _estimated(measure: Measure, quantity: str) -> Optimum:
    """The estimator's infinite-seed optimum of ``measure`` (`optimum` from `base_centre`)."""
    return optimum(measure, base_centre(measure, quantity), np.random.default_rng(0))


@dataclass(frozen=True)
class Exact:
    """A heavy-ball chain's residual of one quantity along a path, in closed form."""
    predicted: Fraction | None      # the engine's exponent (None: undetermined; residuals are then raw slopes)
    exact: float                    # slope of log2 c* at the exact optimum
    estimate: float                 # slope of the estimator's infinite-seed limit (same grids, parabola, re-centring)
    optima: tuple[float, ...]       # exact log2 c* per condition


def exact_residuals(chain: Chain, quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4),
                    mutant: dict[str, Mono] | None = None, quantity: str = "lr",
                    base_betas: tuple[float, float] | None = None) -> Exact:
    """For a quantity other than lr, lr stays at the estimator's infinite-seed limit of the base optimum (`slope`
    holds it at the estimated one), for the exact optima and the estimate alike."""
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    rendered = [render(chain, quad, c, base, training, mutant, base_betas) for c in conditions]
    _heavy_ball(rendered[0], quad)
    lr_log2 = 0.0
    if quantity != "lr":
        lr = _estimated(exact_measure(rendered[0], quad, base, base), "lr")
        if lr.reason:
            raise ValueError(f"the estimator's limit of the base lr has no interior optimum: {lr.reason}")
        lr_log2 = lr.log2_c
    measures = [exact_measure(r, quad, c, base, quantity, lr_log2) for r, c in zip(rendered, conditions)]
    centre = base_centre(measures[0], quantity)
    estimates = [optimum(m, centre, np.random.default_rng(0)) for m in measures]
    if any(o.reason for o in estimates):
        raise ValueError(f"the estimator's limit has no interior optimum: {[o.reason for o in estimates]}")
    optima = tuple(exact_optimum(quad, c, base, r, quantity, lr_log2) for r, c in zip(rendered, conditions))
    x = np.log2([getattr(c, variable(kind)) for c in conditions])

    def fit(y):
        return float(np.polyfit(x, y, 1)[0])

    return Exact(exponent_along(rendered[0], quantity, kind, mutant)[0], fit(optima),
                 fit([o.log2_c for o in estimates]), optima)
