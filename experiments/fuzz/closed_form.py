"""The closed form: heavy-ball SGD's exact expected loss and optimal learning rate on the quadratic."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from experiments.fuzz.optimum import base_centre, optimum
from experiments.fuzz.quadratic import (PATHS, Condition, Measure, Quadratic, Rendered, exponent_along, layout, path,
                                        render)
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


def exact_loss(quad: Quadratic, condition: Condition, base: Condition, lr: float, beta: float) -> float:
    """E L_K / L_0 of heavy ball (m <- beta m + g, W <- W - lr m) by the exact second-moment recursion of the linear
    system (exact for any noise law of variance sigma^2 / B per entry)."""
    tokens_ratio = condition.tokens / base.tokens
    h = quad.curvature(tokens_ratio).flatten().numpy()
    offset2 = (quad.offset(tokens_ratio) ** 2).reshape(quad.n, -1).sum(1).numpy()
    columns = 1 if quad.vector else quad.n
    a = np.stack([np.stack([1 - lr * h, np.full_like(h, -lr * beta)], -1),
                  np.stack([h, np.full_like(h, beta)], -1)], -2)       # (n, 2, 2): one eigen-direction each
    noise = np.outer([-lr, 1.0], [-lr, 1.0]) / condition.batch
    mean, cov = np.tile([1.0, 0.0], (len(h), 1)), np.zeros((len(h), 2, 2))
    with np.errstate(over="ignore", invalid="ignore"):      # a diverging lr: its loss is inf
        for _ in range(condition.steps):
            mean, cov = np.einsum("nij,nj->ni", a, mean), a @ cov @ a.transpose(0, 2, 1) + noise
        total = float((h * (mean[:, 0] ** 2 * offset2 + columns * cov[:, 0, 0])).sum()) / 2
    return total / (float((h * offset2).sum()) / 2) if math.isfinite(total) else math.inf


def exact_measure(rendered: Rendered, quad: Quadratic, condition: Condition, base: Condition) -> Measure:
    """`measured`'s infinite-seed limit for heavy ball: the closed form at each grid point (one column)."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]

    def measure(grid):
        return np.array([[exact_loss(quad, condition, base, lr * 2.0 ** m, beta)] for m in grid])

    return measure


def exact_optimum(quad: Quadratic, condition: Condition, base: Condition, rendered: Rendered) -> float:
    """log2 of the exact optimal lr multiplier on the rendered heavy-ball group."""
    lr, beta = rendered.group["lr"], rendered.group["betas"][0]

    def loss(m):
        return math.log(exact_loss(quad, condition, base, lr * 2.0 ** m, beta))

    grid = np.arange(-20.0, 10.01, 0.5)
    i = int(np.argmin([loss(m) for m in grid]))
    if i in (0, len(grid) - 1):
        raise ValueError("exact optimum outside the search range")
    return float(minimize_scalar(loss, bounds=(grid[i - 1], grid[i + 1]), method="bounded",
                                 options={"xatol": 1e-6}).x)


@dataclass(frozen=True)
class Exact:
    """A heavy-ball chain's lr residual along a path, in closed form."""
    predicted: Fraction | None      # the engine's lr exponent (None: undetermined; residuals are then raw slopes)
    exact: float                    # slope of log2 c* at the exact optimum
    estimate: float                 # slope of the estimator's infinite-seed limit (same grids, parabola, re-centring)
    optima: tuple[float, ...]       # exact log2 c* per condition


def exact_residuals(chain: Chain, quad: Quadratic, kind: str, base: Condition, factors=(1, 2, 4),
                    mutant: dict[str, Mono] | None = None) -> Exact:
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    rendered = [render(chain, quad, c, base, training, mutant) for c in conditions]
    _heavy_ball(rendered[0], quad)
    measures = [exact_measure(r, quad, c, base) for r, c in zip(rendered, conditions)]
    centre = base_centre(measures[0], "lr")
    estimates = [optimum(m, centre, np.random.default_rng(0)) for m in measures]
    if any(o.reason for o in estimates):
        raise ValueError(f"the estimator's limit has no interior optimum: {[o.reason for o in estimates]}")
    optima = tuple(exact_optimum(quad, c, base, r) for r, c in zip(rendered, conditions))
    x = np.log2([getattr(c, PATHS[kind]) for c in conditions])

    def fit(y):
        return float(np.polyfit(x, y, 1)[0])

    return Exact(exponent_along(rendered[0], "lr", kind, mutant)[0], fit(optima), fit([o.log2_c for o in estimates]),
                 optima)
