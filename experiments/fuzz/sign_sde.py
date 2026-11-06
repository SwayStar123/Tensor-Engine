"""The sign readout's finite-memory prediction: the optimal-lr slope of sign / Lion (equal betas) on the quadratic from
p16's limiting SDE (9.3) with the readout's saturated mean response kept, not linearised.

Per entry (sign is entrywise, H diagonal), with h = 1 - beta, lambda = h K, H~ = H sqrt(D) / sigma (B cancels exactly,
p16 section 2) and lr = c sqrt(h / K):

  dX = -c sqrt(lambda) (2 Phi(theta X) - 1) dt + c sqrt(q(h)) dW,  theta = H~ sqrt((2 - h) / lambda),

the drift being E sign(m) for the EMA's stationary law N(H x, h sigma^2 / (B (2 - h))) and q(h) the sign's integrated
covariance (p16 (9.1); both pro answer p16, unverified). As lambda -> oo at fixed H~ the drift linearises to (9.3) and
c* is fixed: lr ~ (h / K)^1/2. At finite lambda, theta (the EMA's mean-to-noise ratio) saturates the drift; its
correction is O(theta^2) = O(H~^2 / (h K)). Dropped: the EMA's lag and zero-initialised layer (both O(1 / lambda)) and
the per-step discreteness. E X(1)^2 comes from the backward Kolmogorov equation (Crank-Nicolson, Il'in-fitted central
differences).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.sparse import diags, identity
from scipy.sparse.linalg import splu
from scipy.stats import norm

from experiments.fuzz.quadratic import Condition, Quadratic, Rendered, layout, path, render, variable
from tensor_engine.calculus import Chain
from tensor_engine.torch_optim import EngineOptimizer

GRID = np.linspace(-8.0, 8.0, 1601)     # X (unit offset RMS 1)
TIME_STEPS = 400
COVARIANCE_TERMS = 200_000              # q(h)'s arcsin series, truncated where (1 - h)^l is negligible


@lru_cache
def integrated_covariance(h: float) -> float:
    """q(h) = h [1 + (4 / pi) sum_l arcsin((1 - h)^l)] (p16 (9.1))."""
    lags = np.arange(1, COVARIANCE_TERMS)
    return h * (1 + 4 / math.pi * float(np.arcsin((1 - h) ** lags).sum()))


def final_second_moment(c: float, h: float, lam: float, force: float, starts: np.ndarray) -> np.ndarray:
    """E X(1)^2 from each start, at curvature ``force`` (H~)."""
    theta = force * math.sqrt((2 - h) / lam)
    drift = -c * math.sqrt(lam) * (2 * norm.cdf(theta * GRID) - 1)
    dx = GRID[1] - GRID[0]
    diffusion = c * c * integrated_covariance(h) / 2
    peclet = drift * dx / (2 * diffusion)
    with np.errstate(invalid="ignore", divide="ignore"):    # Il'in fitting: stable at any cell Peclet number
        fitted = np.where(peclet == 0, 1.0, peclet / np.tanh(peclet))
    advect, spread = drift / (2 * dx), diffusion * fitted / dx ** 2
    generator = diags([-2 * spread, spread[1:] - advect[1:], spread[:-1] + advect[:-1]], [0, -1, 1])
    half = generator / (2 * TIME_STEPS)
    solve = splu((identity(len(GRID)) - half).tocsc()).solve
    explicit = (identity(len(GRID)) + half).tocsr()
    u = GRID ** 2
    for _ in range(TIME_STEPS):
        u = solve(explicit @ u)
    return np.interp(starts, GRID, u)


def optimal_log_lr(quad: Quadratic, condition: Condition, base: Condition, h: float) -> float:
    """log lr* at ``condition``: c* of the quadratic's loss (rows weighted by their curvature) times sqrt(h / K)."""
    lam = h * condition.steps
    curvature = quad.curvature(condition.tokens / base.tokens).flatten().numpy()
    offsets = quad.offset(condition.tokens / base.tokens).reshape(quad.n, -1).numpy()
    rows = {w: offsets[curvature == w].flatten() for w in np.unique(curvature)}

    def loss(log_c):
        return math.log(sum(w * final_second_moment(math.exp(log_c), h, lam, w * math.sqrt(condition.tokens),
                                                    starts).sum() for w, starts in rows.items()))

    found = minimize_scalar(loss, bounds=(-8.0, 4.0), method="bounded", options={"xatol": 1e-6})
    return found.x + 0.5 * math.log(h / condition.steps)


def _sign_of_ema(rendered: Rendered, quad: Quadratic) -> None:
    """Raise unless the group's executed step is the SDE's: m <- beta m + (1 - beta) g, W <- W - lr sign(m)."""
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
        m = beta * m + (1 - beta) * p.grad
        expected = expected - lr * torch.sign(m)
    if not torch.allclose(p.detach(), expected, rtol=1e-10, atol=1e-12):
        raise ValueError(f"the sign SDE reads sign(EMA); {group['transform'].name}'s executed step is not")


def predicted_slope(chain: Chain, quad: Quadratic, kind: str, base: Condition,
                    base_betas: tuple[float, float], factors=(1, 2, 4)) -> float:
    """The slope of log lr* along ``kind`` at the rendered group's betas (its executed step checked to be sign(EMA))."""
    if quad.law != "gaussian" or quad.scaling != "force":
        raise ValueError("the sign SDE reads Gaussian innovations at the weak force")
    conditions = path(kind, base, factors)
    training = quad.training(conditions, base)
    optima = []
    for condition in conditions:
        rendered = render(chain, quad, condition, base, training, base_betas=base_betas)
        _sign_of_ema(rendered, quad)
        betas = rendered.group["betas"]
        optima.append(optimal_log_lr(quad, condition, base, 1 - betas[0]))
    x = np.log([getattr(c, variable(kind)) for c in conditions])
    return float(np.polyfit(x, optima, 1)[0])
