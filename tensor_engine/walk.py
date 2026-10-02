"""How far an optimizer's steps move a parameter under pure-noise gradients: derived, not simulated.

The anytime confinement test (`torch_optim.EngineOptimizer`) divides by this walk, and angle-DoG scales
its filter's shape (`filter_walk`) to it. With i.i.d. Gaussian gradients and steps of a fixed angle, the
angle moved over W steps, in step units, is

    walk(W)^2 = (1 - 1/D) sum_{i,j < W} f(rho_|i-j|)

* ``rho_d``: the lag-d autocorrelation of the momentum filter's output (`calculus.Transform.momentum_filter`).
  Every filter here is a leading tap and a geometric tail, h_0 = a, h_k = c r^k (k >= 1), so
  rho_d = kappa r^d with kappa = (a c + c^2 s) / (a^2 + c^2 s), s = r^2 / (1 - r^2) (`lag_correlation`).
  EMA (Adam, Shampoo, SOAP first moment): a = c = 1 - beta1, so kappa = 1 (`torch_optim.momentum_walk`'s
  model); heavy-ball SGD: a = c = 1; Nesterov (Muon) on the gradient sequence: h_0 = 1 + mu, h_k = mu^(k+1);
  Lion's sign argument: h_0 = 1 - beta1, h_k = beta1 (1 - beta2) beta2^(k-1). Schedule-free's z steps have
  no first moment: rho_d = 0, walk = sqrt(W).
* ``f``: the transform's correlation map (`calculus.Transform.correlation_map`), E<u(A), u(B)> / E|u|^2 for
  jointly Gaussian A, B of entry correlation rho (Mehler: a power series in rho with nonnegative
  coefficients, f(0) = 0, f(1) = 1). Identity for linear directions (SGD); sign: (2/pi) arcsin(rho), exact;
  Adam's per-coordinate normalisation, Shampoo / SOAP preconditioning: identity, assuming the second-moment
  statistics vary slowly (measured within 1.2% of simulation at beta2 = 0.99); orthogonalisation: derived
  linear part plus a tabulated higher-chaos part (`newton_schulz`).
* ``1 - 1/D``: the step's radial part (1/D of an isotropic step on a sphere of dimension D: the matrix,
  or one row / column) is removed by the retraction.

Approximations, so a mismatch with simulation can be traced: orthogonalisation's map (`newton_schulz`);
preconditioner statistics are constant; the walk is stationary (the filter has settled) and on a flat
sphere (`EngineOptimizer` corrects for curvature). The simulator `tests/walk_simulation.noise_walk` is the
test oracle.
"""
from __future__ import annotations

import math

import numpy as np


def momentum_filter(transform, betas=(0.9, 0.99), momentum: float = 0.95,
                    schedule_free: bool = False) -> tuple[float, float, float]:
    """(a, c, r): the step's momentum filter on the gradient sequence, h_0 = a, h_k = c r^k (k >= 1),
    as `torch_optim.EngineOptimizer` / `torch_precond.ChainOptimizer` execute ``transform``. Schedule-free's
    z steps have no first moment."""
    if schedule_free:
        return 1.0, 0.0, 0.0
    return transform.momentum_filter(betas, momentum)


def filter_walk(t: int, kappa: float, r: float) -> float:
    """The stationary pure-noise walk of t steps, in step units, for a linear direction whose steps have
    lag correlation rho_d = kappa r^d (`lag_correlation`): sqrt(t + 2 sum_{1 <= d < t} (t - d) kappa r^d),
    in closed form (accurate for 1 - r >> 1e-7). kappa = 1 is the EMA's `torch_optim.momentum_walk`;
    r = 0: sqrt(t)."""
    if r == 0 or kappa == 0:
        return math.sqrt(t)
    return math.sqrt(t + 2 * kappa * r * ((t - 1) - t * r + r ** t) / (1 - r) ** 2)


def lag_correlation(a: float, c: float, r: float) -> tuple[float, float]:
    """(kappa, r) with rho_d = kappa r^d (d >= 1) for the filter h_0 = a, h_k = c r^k."""
    if r == 0 or c == 0:
        return 0.0, 0.0
    s = r * r / (1 - r * r)
    return (a * c + c * c * s) / (a * a + c * c * s), r


def sphere_dim(rows: int, cols: int, per: str, side: str) -> int:
    """Dimension of the sphere each step is retracted to: the matrix, or one row (fan-in vector) or column."""
    if per != "row":
        return rows * cols
    return cols if side == "in" else rows


def noise_walk(rows: int, cols: int, group: dict, windows, betas=(0.9, 0.99), momentum: float = 0.95,
               schedule_free: bool = False) -> dict[int, float]:
    """Derived angle moved over each window of steps, in units of the step angle, by a sphere matrix
    updated like ``group`` (its transform, per, side; normalised steps) on pure-noise gradients. Same
    meaning as the simulator `tests/walk_simulation.noise_walk`."""
    if not (group.get("sphere") and group.get("step") == "normalized"):
        raise ValueError("the derived walk is in step-angle units: normalised steps on a sphere only")
    from .torch_precond import group_transform       # (a group may name its transform)
    transform = group_transform(group)
    kappa, r = lag_correlation(*momentum_filter(transform, betas, momentum, schedule_free))
    f = transform.correlation_map(rows, cols)
    tangent = 1 - 1 / sphere_dim(rows, cols, group.get("per", "matrix"), group.get("side", "in"))
    out = {}
    for w in windows:
        d = np.arange(1, w)
        total = w + 2 * float(np.sum((w - d) * f(kappa * r ** d))) if w > 1 else float(w)
        out[w] = math.sqrt(tangent * total)
    return out
