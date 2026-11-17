"""Exact linear response of a filtered, RMS-normalised step on the frozen isotropic quadratic (P94 referee).

Per coordinate g_t = h x_t + sigma xi_t, and the readout of the filtered gradient u_t (`linear_filter.Filter`, state
zero before step 0) is replaced by its linear response u_t / (sqrt(v_t) sigma), v_t = sum_{k <= t} h_k^2. In units
of sigma / h the run is linear, y_{t+1} = y_t - eta u_t / sqrt(v_t) with unit noise, so its mean and covariance
recursions give the expected loss, the lr optimum and the filtered SNR without Monte Carlo. Along fixed_tokens (B up,
K = D / B down, y_0 = ratio sqrt(B)) eta = c B for an lr c sqrt(B), so the lr's slope in B is d log2 eta* / d log2 B
- 1/2: the √(B/D) rule's lag and zero-init startup part, with no nonlinearity. With ``rms`` the normaliser is the
filtered state's own RMS sqrt((E u_t)^2 + Var u_t) (over many entries the RMS of u concentrates there, so the run stays
linear given it): noise-dominant this is the run above, mean-dominant the step moves eta along the mean each step
(`run_dominance`).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from scipy.linalg import solve_discrete_lyapunov

from .assumptions import Stated
from .linear_filter import Filter

LINEAR_RESPONSE_QUADRATIC = Stated(
    "linear response on the frozen isotropic quadratic",
    "The batch / duration rule's lag and startup part is read on a frozen isotropic quadratic, g = h x + sigma xi per "
    "coordinate with iid Gaussian xi, the readout replaced by its linear response u_t / (sqrt(v_t) sigma) of the "
    "declared filter (v_t its power sum to step t, state zero at init), the lr optimal per batch (`linear_lag`). The "
    "deterministic-mean premise of the readout's response theorems is false there: the filtered true gradient "
    "h x_{t-j} carries the iterate's own noise, correlated with the noise in the same filter window (P94 referee G3); "
    "the recursion keeps that part exactly, and the filter's lag behind a drifting mean (claim affine_drift_filter: "
    "tau = beta^2 / (1 - beta) for Nesterov) with it; the nonlinear readout's response to them is not derived.")
SLOPE_TOLERANCE = 0.02      # an lr exponent's allowed deviation from 1/2 (a stated tolerance, not derived)
RUNG = 2 ** 0.5             # the duration ladder's ratio
REACH = 64                  # the ladder's top, in filter memories 1 / (1 - slowest)
STEP_BUDGET = 2 ** 14       # the longest run (D / B_min steps) the ladder evaluates at derivation time
COARSE = np.arange(-24, 6.01, 0.25)     # log2 eta searched first; the optimum must be interior
FINE = np.linspace(-0.25, 0.25, 51)     # then about the best coarse point, a parabola through the best fine three


@dataclass(frozen=True)
class _Realisation:
    """z = (y, tails on g, delayed g, tails on y, delayed y): u = p z + a0 xi, the filtered true gradient f = q z."""
    move: np.ndarray        # z -> z' before the step, (n, n)
    noise: np.ndarray       # xi's column
    p: np.ndarray
    q: np.ndarray
    a0: float


def numeric(filter_) -> bool:
    """Whether ``filter_`` is a `Filter` with float coefficients (not symbolic betas), which the recursion needs."""
    return isinstance(filter_, Filter) and all(isinstance(x, float) for x in filter_.taps + sum(filter_.tails, ()))


def _realise(filter_: Filter) -> _Realisation:
    taps, tails = filter_.taps, filter_.tails
    if not numeric(filter_):
        raise TypeError(f"filter {filter_}: the recursion needs float coefficients")
    nt, nd = len(tails), len(taps) - 1
    half = nt + nd                               # one block of buffers (on g, then on y)
    n = 1 + 2 * half
    move, noise, p, q = np.zeros((n, n)), np.zeros(n), np.zeros(n), np.zeros(n)
    move[0, 0], p[0], q[0] = 1.0, taps[0], taps[0]
    for block, vec, fed in ((1, p, 1.0), (1 + half, q, 0.0)):
        for i, (c, r) in enumerate(tails):       # T <- r T + input, contributing c r T
            k = block + i
            move[k, k], move[k, 0], noise[k], vec[k] = r, 1.0, fed, c * r
        for j in range(nd):                      # D_1 <- input, D_j <- D_{j-1}, contributing taps[j]
            k = block + nt + j
            if j:
                move[k, k - 1] = 1.0
            else:
                move[k, 0], noise[k] = 1.0, fed
            vec[k] = taps[j + 1]
    return _Realisation(move, noise, p, q, taps[0])


class _Run(NamedTuple):
    mean: np.ndarray            # E y_K per log2 eta
    variance: np.ndarray        # Var y_K
    mean_snr: np.ndarray        # per step (before its update) and log2 eta: |E f_t| / sqrt(v_t)
    fluct_snr: np.ndarray       # sd(f_t) / sqrt(v_t)
    passed: np.ndarray          # per log2 eta: whether E y_t changed sign (the mean iterate passed W*)

    @property
    def loss(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            loss = self.mean ** 2 + self.variance
        return np.where(np.isfinite(loss), loss, np.inf)


def _step(real: _Realisation, gain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The transition and noise column of y <- y - gain u, batched over ``gain``."""
    first = np.eye(len(real.noise))[0]
    return (real.move - gain[:, None, None] * np.outer(first, real.p),
            real.noise - gain[:, None] * real.a0 * first)


def _run(filter_: Filter, y0: float, steps: int, log2_eta: np.ndarray, trace: bool = False, rms: bool = False) -> _Run:
    """The mean and variance of y_K per log2 eta; with ``trace`` also the filtered SNR's parts per step; ``rms``: the
    normaliser is the state's own RMS (module docstring)."""
    real = _realise(filter_)
    eta = 2.0 ** np.asarray(log2_eta, dtype=float)
    n = len(real.noise)
    z = np.zeros((len(eta), n))
    z[:, 0] = y0
    cov = np.zeros((len(eta), n, n))
    power = filter_.truncated_cross(np.arange(steps), 0)
    mean_snr, fluct_snr = [], []
    passed = np.zeros(len(eta), dtype=bool)
    with np.errstate(all="ignore"):
        for t in range(steps):
            noise = math.sqrt(power[t])
            if trace:
                mean_snr.append(np.abs(z @ real.q) / noise)
                fluct_snr.append(np.sqrt(np.einsum("i,bij,j->b", real.q, cov, real.q)) / noise)
            if rms:     # E u_t^2: its mean squared plus its variance (the noise's a0^2 included)
                noise = np.sqrt((z @ real.p) ** 2 + np.einsum("i,bij,j->b", real.p, cov, real.p) + real.a0 ** 2)
            a, b = _step(real, eta / noise)
            z = np.einsum("bij,bj->bi", a, z)
            cov = a @ cov @ np.swapaxes(a, 1, 2) + b[:, :, None] * b[:, None, :]
            passed |= z[:, 0] * y0 < 0
    return _Run(z[:, 0], cov[:, 0, 0], np.array(mean_snr), np.array(fluct_snr), passed)


def _loss(run: _Run, rms: bool) -> np.ndarray:
    """The run's expected final loss; with ``rms`` infinite where the mean iterate passed W*: a nearly deterministic
    run that passes it oscillates about it on its filter's lag, and its loss has spurious minima there."""
    return np.where(run.passed, np.inf, run.loss) if rms else run.loss


@functools.cache
def optimum(filter_: Filter, y0: float, steps: int, rms: bool = False) -> float:
    """log2 eta minimising the expected final loss (`_loss`): the `COARSE` grid (raised to reach y_0 / K, the
    mean-dominant move, where that is above 1), the `FINE` one about its best point, and the vertex of the parabola
    through the best fine point and its neighbours (deterministic, two recursions; cached)."""
    if steps < 1:
        raise ValueError(f"a run of {steps} steps has no optimum")
    coarse = COARSE + max(0, math.ceil(math.log2(y0 / steps)))
    best = int(np.argmin(_loss(_run(filter_, y0, steps, coarse, rms=rms), rms)))
    if not 0 < best < len(coarse) - 1:
        raise ValueError(f"optimum at the edge of log2 eta in [{coarse[0]}, {coarse[-1]}]")
    grid = coarse[best] + FINE
    loss = np.log(_loss(_run(filter_, y0, steps, grid, rms=rms), rms))
    i = min(max(int(np.argmin(loss)), 1), len(grid) - 2)
    left, centre, right = loss[i - 1:i + 2]
    curvature = left - 2 * centre + right
    shift = 0.0 if not np.isfinite(curvature) or curvature <= 0 else (left - right) / (2 * curvature)
    return float(grid[i] + shift * (grid[1] - grid[0]))


def slope_lin(filter_: Filter, ratio: float, tokens: float, batches=(1, 2, 4), rms: bool = False) -> float:
    """The exact linear-response fixed_tokens slope d log lr* / d log B (1/2 under the √(B/D) rule, 1 under B/D)
    over ``batches`` at D = ``tokens``, ``ratio`` the per-sample A / sigma (B = 1 is one sample); ``rms`` as `_run`."""
    log2_eta = [optimum(filter_, ratio * math.sqrt(b), round(tokens / b), rms) for b in batches]
    return float(np.polyfit(np.log2(batches), log2_eta, 1)[0]) - 0.5


@dataclass(frozen=True)
class SnrPath:
    """The filtered SNR rho_t s_t = rms(f_t) / (sqrt(v_t) sigma) along a run, split into the mean path |E f_t| and the
    iterate's self-induced fluctuation sd(f_t) (total^2 = mean^2 + fluctuation^2)."""
    mean: np.ndarray
    fluctuation: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return np.hypot(self.mean, self.fluctuation)

    @property
    def peak(self) -> float:
        return float(self.total.max())

    @property
    def run_mean(self) -> float:
        return float(self.total.mean())


def snr_path(filter_: Filter, y0: float, steps: int, log2_eta: float | None = None) -> SnrPath:
    """The filtered SNR along the run from y_0 = A / sigma per step, at log2 eta (default: the `optimum`)."""
    eta = optimum(filter_, y0, steps) if log2_eta is None else log2_eta
    run = _run(filter_, y0, steps, np.array([eta]), trace=True)
    return SnrPath(run.mean_snr[:, 0], run.fluct_snr[:, 0])


def contraction(filter_: Filter, y0: float, steps: int) -> float:
    """z0 = -2 log(E y_K / y_0) at the `optimum`: the linear surrogate's realised contraction of the mean (P99's lag-free
    root e^z + z - 1 = R read off the exact run, which carries the long-run noise covariance)."""
    run = _run(filter_, y0, steps, np.array([optimum(filter_, y0, steps)]))
    return -2 * math.log(abs(float(run.mean[0])) / y0)


def gain(filter_: Filter, y0: float, steps: int) -> float:
    """The optimum's stationary per-step gain a = eta / sqrt(sum_k h_k^2) on the raw filtered gradient."""
    return 2.0 ** optimum(filter_, y0, steps) / math.sqrt(filter_.power_sum(2))


def stationary_snr(filter_: Filter, a: float) -> float:
    """R = E f^2 / (v sigma^2) at stationarity under y <- y - a u (no signal): the iterate's self-induced filtered SNR
    squared, from the realisation's discrete Lyapunov equation (P101 (8)-(10) for Nesterov)."""
    real = _realise(filter_)
    move, noise = _step(real, np.array([a]))
    if max(abs(np.linalg.eigvals(move[0]))) >= 1:
        raise ValueError(f"gain {a}: the recursion is unstable")
    cov = solve_discrete_lyapunov(move[0], np.outer(noise[0], noise[0]))
    return float(real.q @ cov @ real.q / filter_.power_sum(2))


def duration_ladder(filter_: Filter, spread: float = 4.0) -> tuple[int, ...]:
    """The runs K_min `passing_from` evaluates: one memory 1 / (1 - slowest) to `REACH` memories, ratio `RUNG`, cut
    where the longest run, K_min times the batch range's ``spread`` B_max / B_min, passes `STEP_BUDGET`."""
    memory = 1 / (1 - filter_.slowest)
    top = min(math.ceil(REACH * memory), math.floor(STEP_BUDGET / spread))
    return tuple(sorted({min(top, math.ceil(memory * RUNG ** j))
                         for j in range(math.ceil(math.log(REACH, RUNG)) + 1)} - {0}))


@functools.cache
def passing_from(filter_: Filter, ratio: float, batches=(1, 2, 4), theta: float = SLOPE_TOLERANCE) -> int:
    """The smallest rung K of `duration_ladder` at and above which every rung has |`slope_lin` - 1/2| <= ``theta``
    (K = D / max(batches)), scanned down from the top: the next rung below fails. Between rungs and past the top
    nothing is evaluated (the deviation is not monotone in K: it crosses 1/2 and returns). Refused if the top rung
    fails or the budget leaves no rung."""
    top, spread = max(batches), max(batches) / min(batches)
    ladder = duration_ladder(filter_, spread)
    passing = None
    for k in reversed(ladder):
        if abs(slope_lin(filter_, ratio, k * top, batches) - 0.5) > theta:
            break
        passing = k
    if passing is None:
        raise ValueError(f"A / sigma {ratio:g}: the lag slope is not within {theta:g} of 1/2 at the ladder's top "
                         f"K = {ladder[-1] if ladder else 0} (at most {REACH} filter memories and {STEP_BUDGET} steps "
                         "a run)")
    return passing
