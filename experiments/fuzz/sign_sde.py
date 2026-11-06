"""The sign readout's finite-memory slopes: the optimal-lr slope of sign / Lion (equal betas) on the quadratic from
p16's limiting SDE (9.3) with the readout's saturation kept.

Per entry (sign is entrywise, H diagonal), with h = 1 - beta, lambda = h K, H~ = H sqrt(D) / sigma (for Gaussian
innovations B cancels exactly, p16 section 2) and lr = c sqrt(h / K):

  dX = -c sqrt(lambda) (2 Phi(theta X) - 1) dt + c sqrt(q(h, theta X)) dW,  theta = H~ sqrt((2 - h) / lambda),

the drift being E sign(m) for the EMA's stationary law N(H x, h sigma^2 / (B (2 - h))) and q its integrated covariance,
taken at mean 0 (p16 (9.1); pro answer p16, unverified) or saturated at the local mean (`_covariance_table`). As
lambda -> oo at fixed H~ both linearise to (9.3) and c* is fixed: lr ~ (h / K)^1/2. The excess is O(H~^2 / lambda);
corrections of the same order stay dropped (the EMA's lag and zero start, per-step discreteness), so the two variants
bracket the finite-memory slope only roughly. E X(1)^2 comes from the backward Kolmogorov equation (Crank-Nicolson,
Il'in-fitted central differences).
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
MEANS = np.linspace(0.0, 20.0, 801)     # the covariance table's |normalised mean| (beyond: 0 to float precision)
ANGLES = np.linspace(0.0, math.pi / 2, 4001)
MEMORIES = 40                           # lags summed: (1 - h)^l down to e^-40
BOUNDS = (-8.0, 4.0)                    # log c searched


@lru_cache
def _covariance_table(h: float) -> np.ndarray:
    """q(h, a) on `MEANS`: h [Var + 2 sum_l Cov_l] of sign(a + Z_k), Z the EMA's stationary law normalised, lag-l
    correlation r = (1 - h)^l. d E[s s'] / dr = 4 phi_2(a, a; r), so Cov_l = 4 int_0^r e^(-a^2/(1+t)) / (2 pi
    sqrt(1 - t^2)) dt, in t = sin(u) (no endpoint singularity)."""
    lags = np.arange(1, math.ceil(MEMORIES / h) + 1)
    ends = np.arcsin((1 - h) ** lags)
    table = []
    for mean in MEANS:
        density = np.exp(-mean ** 2 / (1 + np.sin(ANGLES))) / (2 * math.pi)
        cumulative = np.concatenate(([0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(ANGLES))))
        response = 2 * norm.cdf(mean) - 1
        table.append(h * (1 - response ** 2 + 8 * np.interp(ends, ANGLES, cumulative).sum()))
    return np.array(table)


def integrated_covariance(h: float, mean) -> np.ndarray:
    """The sign readout's integrated covariance per unit h-time at normalised EMA mean ``mean`` (p16 (9.1) at 0)."""
    return np.interp(np.abs(mean), MEANS, _covariance_table(h))


def final_second_moment(c: float, h: float, lam: float, force: float, starts: np.ndarray,
                        saturated_covariance: bool) -> np.ndarray:
    """E X(1)^2 from each start, at curvature ``force`` (H~); the covariance at the local mean or at mean 0."""
    theta = force * math.sqrt((2 - h) / lam)
    drift = -c * math.sqrt(lam) * (2 * norm.cdf(theta * GRID) - 1)
    dx = GRID[1] - GRID[0]
    diffusion = c * c * integrated_covariance(h, theta * GRID if saturated_covariance else 0.0) / 2
    with np.errstate(invalid="ignore", divide="ignore"):    # Il'in fitting: stable at any cell Peclet number
        peclet = drift * dx / (2 * diffusion)
        fitted = np.where(peclet == 0, 1.0, peclet / np.tanh(peclet))
        spread = np.where(np.isfinite(fitted), diffusion * fitted, np.abs(drift) * dx / 2) / dx ** 2
    advect = drift / (2 * dx)
    generator = diags([-2 * spread, spread[1:] - advect[1:], spread[:-1] + advect[:-1]], [0, -1, 1])
    half = generator / (2 * TIME_STEPS)
    solve = splu((identity(len(GRID)) - half).tocsc()).solve
    explicit = (identity(len(GRID)) + half).tocsr()
    u = GRID ** 2
    for _ in range(TIME_STEPS):
        u = solve(explicit @ u)
    return np.interp(starts, GRID, u)


def optimal_log_lr(quad: Quadratic, condition: Condition, base: Condition, h: float,
                   saturated_covariance: bool) -> float:
    """log lr* at ``condition``: c* of the quadratic's loss (rows weighted by their curvature) times sqrt(h / K)."""
    lam = h * condition.steps
    curvature = quad.curvature(condition.tokens / base.tokens).flatten().numpy()
    offsets = quad.offset(condition.tokens / base.tokens).reshape(quad.n, -1).numpy()
    rows = {w: offsets[curvature == w].flatten() for w in np.unique(curvature)}

    def loss(log_c):
        return math.log(sum(w * final_second_moment(math.exp(log_c), h, lam, w * math.sqrt(condition.tokens),
                                                    starts, saturated_covariance).sum() for w, starts in rows.items()))

    found = minimize_scalar(loss, bounds=BOUNDS, method="bounded", options={"xatol": 1e-6})
    if min(abs(found.x - bound) for bound in BOUNDS) < 1e-3:
        raise ValueError(f"the optimal log c {found.x:.3f} sits at the search bound {BOUNDS}")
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


def predicted_slope(chain: Chain, quad: Quadratic, kind: str, base: Condition, base_betas: tuple[float, float],
                    saturated_covariance: bool, factors=(1, 2, 4)) -> float:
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
        optima.append(optimal_log_lr(quad, condition, base, 1 - betas[0], saturated_covariance))
    x = np.log([getattr(c, variable(kind)) for c in conditions])
    return float(np.polyfit(x, optima, 1)[0])
