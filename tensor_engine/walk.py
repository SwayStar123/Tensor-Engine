"""How far an optimizer's steps move a parameter under pure-noise gradients: derived, not simulated.

Angle-DoG (`torch_optim.EngineOptimizer`) scales its filter's shape (`filter_walk`) to this walk; the
anytime confinement test uses the same pieces followed exactly on the sphere (`window_null`, last
section). With i.i.d. Gaussian gradients and steps of a fixed angle, the angle moved over W steps, in step
units, is

    walk(W)^2 = (1 - 1/D) sum_{i,j < W} f(rho_|i-j|)

* ``rho_d``: the lag-d autocorrelation of the momentum filter's output. Each transform states its executed filter
  (`calculus.Transform.momentum_filter`) as a leading tap and a geometric tail, h_0 = a, h_k = c r^k (k >= 1), so
  rho_d = kappa r^d with kappa = (a c + c^2 s) / (a^2 + c^2 s), s = r^2 / (1 - r^2) (`lag_correlation`); an EMA
  (a = c = 1 - beta1) has kappa = 1 (`torch_optim.momentum_walk`'s model); no first moment (b1 = 0): rho_d = 0, walk = sqrt(W).
* ``f``: the transform's correlation map (`calculus.Transform.correlation_map`), E<u(A), u(B)> / E|u|^2 for
  jointly Gaussian A, B of entry correlation rho (Mehler: a power series in rho with nonnegative coefficients,
  f(0) = 0, f(1) = 1); each transform states its own, with its approximation. Where the stated map is only
  adequate at some shapes (orthogonalisation) it is measured at the matrix's own shape (`_per_shape_map`).
* ``1 - 1/D``: the step's radial part (1/D of an isotropic step on a sphere of dimension D: the matrix,
  or one row / column) is removed by the retraction.

Approximations, so a mismatch with simulation can be traced: orthogonalisation's map is measured at the shape, to
`WALK_MAP_ERROR`; preconditioner statistics are constant (Adam's first steps are modelled in the confinement null,
`adam_noise`, not here: DoG's walk is calibrated at 100 steps); the walk is stationary (the filter has settled) and on a flat
sphere (`EngineOptimizer` corrects for curvature). The simulator `tests/walk_simulation.noise_walk` is the
test oracle.
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .claims.schedules import CONFINEMENT_NULL_SPREAD

from .calculus import group_transform


def momentum_filter(transform, betas=(0.9, 0.99)) -> tuple[float, float, float]:
    """(a, c, r): the step's momentum filter on the gradient sequence, h_0 = a, h_k = c r^k (k >= 1),
    as `torch_optim.EngineOptimizer` executes ``transform``."""
    return transform.momentum_filter(betas)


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


def decay_correlation_factor(transform, betas, a: float, rows: int, cols: int) -> float:
    """Correlation inflation ``K_a`` for a decayed stationary update sequence.

    This is ``1 + 2 sum_(d>=1) a^d f(kappa r^d)`` from claim
    ``weight_decay_equilibrium`` (d), using the transform's shape-refined null
    correlation map. It assumes stationary steps: claim (d)'s Toeplitz Gram
    holds from step 0, after any optimizer burn-in. Terms end when geometric
    decay reaches float resolution.
    """
    if abs(a) >= 1:
        raise ValueError("decay contraction must satisfy |a| < 1")
    kappa, r = lag_correlation(*transform.momentum_filter(betas))
    correlation = _per_shape_map(transform, rows, cols)
    if a == 0:
        return 1.0
    n = math.ceil(math.log(np.finfo(float).eps) / math.log(abs(a)))
    d = np.arange(1, n + 1)
    total = np.sum(a ** d * correlation(kappa * r ** d))
    return 1 + 2 * float(total)


def sphere_dim(rows: int, cols: int, per: str, side: str) -> int:
    """Dimension of the sphere each step is retracted to: the matrix, or one row (fan-in vector) or column."""
    if per != "row":
        return rows * cols
    return cols if side == "in" else rows


WALK_MAP_ERROR = 5e-4      # standard error of a measured per-shape map: ~0.2% of the walk (map sensitivity ~4)


def _per_shape_map(transform, rows: int, cols: int) -> Callable[[np.ndarray], np.ndarray]:
    """The transform's correlation map at this shape: its stated map, or, where it names a stateless direction
    (`calculus.Transform.null_map_sampler`, e.g. orthogonalisation, whose stated higher-chaos table is for one shape and
    off by 1-3% at 32 x 32 .. 128 x 344), that direction measured on Gaussian pairs at the shape (`sampled_map`),
    to ``WALK_MAP_ERROR``. The same underlying samples serve both calculations."""
    from .sampled_map import null_correlation_map
    f = null_correlation_map(transform, rows, cols)
    return f.refine(WALK_MAP_ERROR) if hasattr(f, "refine") else f


def noise_walk(rows: int, cols: int, group: dict, windows, betas=(0.9, 0.99)) -> dict[int, float]:
    """Derived angle moved over each window of steps, in units of the step angle, by a sphere matrix
    updated like ``group`` (its transform, per, side; normalised steps) on pure-noise gradients. Same
    meaning as the simulator `tests/walk_simulation.noise_walk`."""
    if not (group.get("sphere") and group.get("step") == "normalized"):
        raise ValueError("the derived walk is in step-angle units: normalised steps on a sphere only")
    transform = group_transform(group)
    kappa, r = lag_correlation(*momentum_filter(transform, betas))
    f = _per_shape_map(transform, rows, cols)
    tangent = 1 - 1 / sphere_dim(rows, cols, group.get("per", "matrix"), group.get("side", "in"))
    out = {}
    for w in windows:
        d = np.arange(1, w)
        total = w + 2 * float(np.sum((w - d) * f(kappa * r ** d))) if w > 1 else float(w)
        out[w] = math.sqrt(tangent * total)
    return out


# ----- the confinement null: the executed walk on the sphere, exactly (`torch_optim` anytime test) -----------
#
# The flat walk above, bent onto the sphere by arccos(exp(-Theta^2 / 2)), is exact only to second order in
# the angle: a coherent stretch of momentum steps follows a great circle (cos Theta), an incoherent one
# multiplies step cosines (exp(-Theta^2 / 2)), and their fourth-order terms differ by Theta^4 / 12, a few
# percent of the angle at the operating Theta ~ 0.6: more than the detector's margin. Below, the walk is
# followed exactly in the high-dimensional limit: the unit steps' Gram matrix is derived (the momentum
# filter truncated at the first step, then the transform's correlation map), every inner product between
# the iterate, the window's start and the steps then follows from the executed retraction, and the angle
# concentrates on the result (fluctuations O(D^-1/2), mean correction O(1/D)). Its spread comes from the
# same recursion, first order in the Gram matrix's sampling fluctuations (`sphere_walk_null`).

def filter_gram(filt: tuple[float, float, float], start: int, stop: int) -> np.ndarray:
    """Correlations of the inputs the transform sees at steps start..stop-1 (step 0: the filter's first,
    its state starting at zero), for the filter h_0 = a, h_j = c r^j truncated at the first gradient: step
    k's input is sum_{j <= k} h_j g_{k-j}, so for i < k = i + d, with s_i = r^2 (1 - r^(2i)) / (1 - r^2),
    <in_i, in_k> = c r^d (a + c s_i) and |in_i|^2 = a^2 + c^2 s_i. Stationary limit: kappa r^d
    (`lag_correlation`)."""
    a, c, r = filt
    i = np.arange(start, stop, dtype=float)
    if r == 0 or c == 0:
        return np.eye(len(i))
    s = r * r * (1 - r ** (2 * i)) / (1 - r * r)
    norm = a * a + c * c * s
    lo = np.minimum.outer(i, i)
    d = np.abs(np.subtract.outer(i, i))
    cross = c * r ** d * (a + c * r * r * (1 - r ** (2 * lo)) / (1 - r * r))
    gram = np.where(d > 0, cross, np.diag(norm))
    return gram / np.sqrt(np.outer(norm, norm))


def step_gram(filt: tuple[float, float, float], f: Callable[[np.ndarray], np.ndarray], start: int,
              stop: int) -> np.ndarray:
    """E<u_i, u_k> for the unit steps taken on pure noise at steps start..stop-1: the transform's
    correlation map f (`correlation_map`) applied to its inputs' correlations (`filter_gram`). A map with a ``gram``
    method (`sampled_map.EarlyMap`: a transform whose preconditioner is not stationary in the first steps,
    `calculus.Transform.early_steps`) gives the steps' Gram itself."""
    early = getattr(f, "gram", None)
    gram = early(filter_gram(filt, start, stop), start) if early else f(filter_gram(filt, start, stop))
    gram = np.array(gram, dtype=float)
    np.fill_diagonal(gram, 1.0)
    return gram


def history_start(t: int, window: int, filt: tuple[float, float, float], tol: float = 1e-6) -> int:
    """The first step the exact null at step t needs: earlier steps correlate with the window's by less
    than ``tol`` (lag correlation <= r^lag, since f(rho) <= rho), so the walk may restart there from a
    point independent of the steps."""
    r = filt[2]
    burn = 0 if r == 0 or filt[1] == 0 else math.ceil(math.log(tol) / math.log(r))
    return max(0, t - window - burn)


def sphere_walk_null(gram: np.ndarray, angles, window: int, dim: int, numel: int | None = None
                     ) -> tuple[float, float, float]:
    """(E theta^2, Var theta^2 / (E theta^2)^2, map sensitivity) for theta, the angle between the iterate
    after the last ``window`` steps and before them, of a point on a sphere of dimension ``dim`` taking the executed
    normalised steps and retraction x <- (x - a_k u_k) / |x - a_k u_k| with angles a_k = ``angles`` along
    unit directions u_k with Gram matrix ``gram``, independent of the start point (pure noise).

    Mean: in high dimension the inner products concentrate and the walk is followed exactly: with
    p_k = (<x_k, u_j>)_j and q_k = <x_k, x_s> (s: the window's start), n_k^2 = 1 - 2 a_k p_k[k] + a_k^2,
    p_{k+1} = (p_k - a_k gram[k]) / n_k, q_{k+1} = (q_k - a_k p_s[k]) / n_k, theta = arccos q_end. The
    step's random radial part (variance 1/dim) is removed by the retraction, so the tangent step is
    a_k sqrt(1 - 1/dim) (the leading finite-size correction).

    Spread: theta^2 is a function of the Gram matrix A of (x_0, u_0, u_1, ...). Its sampling fluctuations
    are those of ``numel`` (default ``dim``) i.i.d. Gaussian coordinates, each vector normalised (every
    step is rescaled to its exact length): Cov(dA_ij, dA_kl) = (A_ik A_jl + A_il A_jk) / numel, so to
    first order Var theta^2 = (2 / numel) tr(M A M A) with M = d theta^2 / dA (normalisation included).
    A coherent path of exactly normalised steps fluctuates less than sqrt(2 / numel) (a fully coherent
    one not at all). Assumption: the steps' fourth moments are those of normalised Gaussian vectors
    (the inner products' sampling noise is Wishart): exact to first order for linear directions of
    Gaussian noise, an approximation for nonlinear ones (sign, orthogonalisation). M is computed by the
    recursion's adjoint (reverse mode by hand: O(n^2)).

    Map sensitivity: the relative change of E theta^2 per unit error in the steps' correlation map, at
    most (the error shifts every off-diagonal Gram entry): sum_{i != j} |d theta^2 / dG_ij| / theta^2.
    It sets how precisely a measured map must be known (`torch_optim.EngineOptimizer.confinement_null`)."""
    gram = np.asarray(gram, dtype=float)
    n = len(gram)
    eta = np.asarray(angles, dtype=float) * math.sqrt(1 - 1 / dim)
    start = n - window
    # forward: p starts as <x_0, u_j> = 0 (the start point is independent of the steps)
    p, ps, q = np.zeros(n), None, 1.0
    history = []                                   # (p_k, n_k, q_{k+1}) for the adjoint
    for k in range(n):
        if k == start:
            ps, q = p.copy(), 1.0
        norm = math.sqrt(1 - 2 * eta[k] * p[k] + eta[k] ** 2)
        if k >= start:
            q = (q - eta[k] * ps[k]) / norm
        p = (p - eta[k] * gram[k]) / norm
        history.append((p, norm, q))
    theta = 2 * math.asin(math.sqrt(max((1 - q) / 2, 0.0)))
    # adjoint: d theta^2 / d (the normalised Gram matrix G of x_0, u_0, ..., read row-wise)
    m_g = np.zeros((n + 1, n + 1))
    lam_q = -2 * theta / math.sin(theta) if theta > 0 else 0.0
    lam_p, lam_ps = np.zeros(n), np.zeros(n)
    for k in range(n - 1, -1, -1):
        p_next, norm, q_next = history[k]
        d_norm = -(lam_p @ p_next) / norm
        if k >= start:
            d_norm -= lam_q * q_next / norm
            lam_ps[k] -= eta[k] * lam_q / norm
            lam_q = lam_q / norm
        m_g[k + 1, 1:] -= eta[k] * lam_p / norm
        lam_p = lam_p / norm
        lam_p[k] -= d_norm * eta[k] / norm
        if k == start:
            lam_p = lam_p + lam_ps
    m_g[0, 1:] = lam_p
    # through the normalisation G_ij = A_ij / sqrt(A_ii A_jj) at unit diagonal; the diagonal of G is fixed
    a = np.eye(n + 1)
    a[1:, 1:] = gram
    np.fill_diagonal(m_g, 0.0)
    m = m_g.copy()
    np.fill_diagonal(m, -0.5 * ((m_g + m_g.T) * a).sum(axis=1))
    m = 0.5 * (m + m.T)
    size = dim if numel is None else numel
    rel_var = CONFINEMENT_NULL_SPREAD.evaluate(a=a, derivative=m, numel=size, mean=theta * theta)
    # an error e(rho) in the correlation map shifts the steps' Gram by e at every pair: |d theta^2| <=
    # max|e| sum_{i != j} |dtheta^2 / dG_ij|
    sensitivity = float(np.abs(m_g[1:, 1:]).sum()) / theta ** 2
    return theta * theta, rel_var, sensitivity


def confinement_schedule(r: float) -> tuple[int, int]:
    """(window, check_every) of the confinement test for momentum filters whose slowest tail ratio is ``r``
    (`lag_correlation`); the first window starts at step ``check_every``, so the first check is at
    ``window + check_every``. Derived from the walk, not chosen:

    * The statistic is the moved angle^2 over its exact null (`window_null`), whose sd is a few 1e-3 here
      (sqrt(2 / D)-ish, independent of the window), and it fires 3 sd below 1. What a window can test is set
      by the filter's memory m = 1 / (1 - r). Within m steps the momentum makes the steps one coherent push
      whatever the gradient's signal does, so the moved angle says nothing about restoring forces (a fully
      coherent path has no spread: the Wishart model of `sphere_walk_null` bounds it from above). The filter's
      correlation has decayed to e^-3 (the settling criterion) after 3 m steps: window = 3 m is the shortest
      that tests confinement rather than the filter.
    * A check every m steps: successive statistics share 2/3 of their steps and a later check adds steps
      decorrelated from the earlier ones by e^-1, so the onset is localised to within m, and the 3-sigma
      threshold applies per check (nominal false-trigger rate per check).
    * The first window starts at step 0 when every transform's null is exact from the init
      (`first_window_start`). The null follows the momentum filter exactly from step 0 (`filter_gram`); what it
      took as constant, the preconditioner's statistics, is not in the first steps (Adam's second moment averages
      t squared gradients; step 0 is a sign: measured on pure noise, a window from 0 moved 1.7% less than the
      stationary null for the Adam head, statistic -0.36%, about -1 sd, a 2% false-trigger rate at that one
      check instead of 0.135%). Adam's early steps are now modelled (`adam_noise`, through
      `calculus.Transform.early_steps`), so the window may start at 0. A transform that does not model its
      state (Shampoo, SOAP) keeps one filter memory (the error per step falls as 1 / t).

    Hence with Muon momentum 0.95 (m = 20) and Adam: window 60, a check every 20 steps, the first at t = 60 (80 with
    a transform whose early steps are not modelled), where the fixed 100 / 25 with a settling delay first checked
    at 175."""
    memory = math.ceil(1 / (1 - r) - 1e-9) if r > 0 else 1                # (1 / (1 - 0.9) is 10.000000000000002)
    return 3 * memory, memory


def first_window_start(check_every: int, transforms) -> int:
    """The step the first confinement window may start at: 0 if every transform's null is exact from the init
    (`calculus.Transform.null_from_start`: stateless given the momentum filter, or its early steps modelled),
    else one filter memory, ``check_every``."""
    return 0 if all(t.null_from_start for t in transforms) else check_every


def confinement_floor(weights, sensitivities, map_errors) -> float:
    """The null's own systematic accuracy, as a relative error of the statistic: the bound on the error of each
    matrix's step-correlation map (``map_errors``: `adam_noise.remainder` for Adam's early steps,
    `sampled_map.SampledMap.interpolation_error` for a measured map; stated exact maps 0), times that matrix's
    map sensitivity (`sphere_walk_null`'s third value: the relative change of its null per unit map error), averaged
    with the statistic's weights. The detector's sd shrinks as sqrt(2 / D) with the model's size; this does not, so a
    threshold of 3 sd alone would tighten below what the null can resolve and fire on its own error. The
    threshold uses sqrt(sd^2 + floor^2) (`torch_optim.EngineOptimizer.confinement_threshold`); real confinement
    moves the statistic by 2-15%. Not included: the O(1/D) finite-size term of the null's mean (relative size
    ~ Theta^2 / D against the sd sqrt(2 / D): it shrinks faster) and the preconditioner states the transforms do
    not model."""
    total = sum(weights)
    return sum(w * s * e for w, s, e in zip(weights, sensitivities, map_errors)) / total


def window_null(filt: tuple[float, float, float], f: Callable[[np.ndarray], np.ndarray], angles, window: int,
                dim: int, numel: int) -> tuple[float, float, float]:
    """`sphere_walk_null` for the last ``window`` of the steps taken so far, ``angles`` (one per step since
    the filter's first, the executed step angles): the steps' Gram from the momentum filter ``filt`` and
    correlation map ``f``, from the first step still correlated with the window (`history_start`)."""
    t = len(angles)
    start = history_start(t, window, filt)
    return sphere_walk_null(step_gram(filt, f, start, t), angles[start:], window, dim, numel)
