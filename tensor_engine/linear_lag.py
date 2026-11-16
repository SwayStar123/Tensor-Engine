"""Exact linear response of a filtered, RMS-normalised step on the frozen isotropic quadratic (P94 referee).

Per coordinate g_t = h x_t + sigma xi_t, and the readout of the filtered gradient u_t (`linear_filter.Filter`, state
zero before step 0) is replaced by its linear response u_t / (sqrt(v_t) sigma), v_t = sum_{k <= t} h_k^2. In units
of sigma / h the run is linear, y_{t+1} = y_t - eta u_t / sqrt(v_t) with unit noise, so its mean and covariance
recursions give the expected loss, the lr optimum and the filtered SNR without Monte Carlo. Along fixed_tokens (B up,
K = D / B down, y_0 = ratio sqrt(B)) eta = c B for an lr c sqrt(B), so the lr's slope in B is d log2 eta* / d log2 B
- 1/2: the √(B/D) rule's lag and zero-init startup part, with no nonlinearity.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .assumptions import Stated
from .linear_filter import Filter

LINEAR_RESPONSE_QUADRATIC = Stated(
    "linear response on the frozen isotropic quadratic",
    "The batch / duration rule's lag and startup part is read on a frozen isotropic quadratic, g = h x + sigma xi per "
    "coordinate with iid Gaussian xi, the readout replaced by its linear response u_t / (sqrt(v_t) sigma) of the "
    "declared filter (v_t its power sum to step t, state zero at init), the lr optimal per batch (`linear_lag`). The "
    "deterministic-mean premise of the readout's response theorems is false there: the filtered true gradient "
    "h x_{t-j} carries the iterate's own noise, correlated with the noise in the same filter window (P94 referee G3); "
    "the recursion keeps that part exactly, the nonlinear readout's response to it is not derived.")
LAG_TOLERANCE = 0.02        # |slope_lin - 1/2| the duration condition allows (a stated tolerance, not derived)
ZOOM_ROUNDS = 10            # each shrinks the bracket of log2 eta by ZOOM
ZOOM = 4
COARSE = np.arange(-24, 6.01, 0.25)     # log2 eta searched first; the optimum must be interior


@dataclass(frozen=True)
class _Realisation:
    """z = (y, tails on g, delayed g, tails on y, delayed y): u = p z + a0 xi, the filtered true gradient f = q z."""
    move: np.ndarray        # z -> z' before the step, (n, n)
    noise: np.ndarray       # xi's column
    p: np.ndarray
    q: np.ndarray
    a0: float


def _realise(filter_: Filter) -> _Realisation:
    taps, tails = filter_.taps, filter_.tails
    if not all(isinstance(x, float) for x in taps + sum(tails, ())):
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


def _run(filter_: Filter, y0: float, steps: int, log2_eta: np.ndarray, trace: bool = False):
    """Expected final y^2 per log2 eta; with ``trace`` also the filtered SNR's mean and fluctuation parts per step
    (before its update)."""
    real = _realise(filter_)
    eta = 2.0 ** np.asarray(log2_eta, dtype=float)
    n = len(real.noise)
    first = np.eye(n)[0]
    z = np.zeros((len(eta), n))
    z[:, 0] = y0
    cov = np.zeros((len(eta), n, n))
    power = filter_.truncated_cross(np.arange(steps), 0)
    mean_snr, fluct_snr = [], []
    with np.errstate(all="ignore"):
        for t in range(steps):
            root = math.sqrt(power[t])
            if trace:
                mean_snr.append(np.abs(z @ real.q) / root)
                fluct_snr.append(np.sqrt(np.einsum("i,bij,j->b", real.q, cov, real.q)) / root)
            s = eta / root
            a = real.move - s[:, None, None] * np.outer(first, real.p)
            b = real.noise - s[:, None] * real.a0 * first
            z = np.einsum("bij,bj->bi", a, z)
            cov = a @ cov @ np.swapaxes(a, 1, 2) + b[:, :, None] * b[:, None, :]
        loss = z[:, 0] ** 2 + cov[:, 0, 0]
    loss = np.where(np.isfinite(loss), loss, np.inf)
    return (loss, np.array(mean_snr), np.array(fluct_snr)) if trace else loss


def optimum(filter_: Filter, y0: float, steps: int) -> float:
    """log2 eta minimising the expected final loss: the `COARSE` grid, then `ZOOM_ROUNDS` grids shrinking about the
    best point (deterministic)."""
    loss = _run(filter_, y0, steps, COARSE)
    best = int(np.argmin(loss))
    if not 0 < best < len(COARSE) - 1:
        raise ValueError(f"optimum at the edge of log2 eta in [{COARSE[0]}, {COARSE[-1]}]")
    centre, width = COARSE[best], COARSE[1] - COARSE[0]
    for _ in range(ZOOM_ROUNDS):
        grid = centre + width * np.linspace(-1, 1, 2 * ZOOM + 1)
        centre, width = grid[int(np.argmin(_run(filter_, y0, steps, grid)))], width / ZOOM
    return float(centre)


def slope_lin(filter_: Filter, ratio: float, tokens: float, batches=(1, 2, 4)) -> float:
    """The exact linear-response fixed_tokens slope d log lr* / d log B (1/2 under the √(B/D) rule) over ``batches``
    at D = ``tokens``, ``ratio`` the per-sample A / sigma (B = 1 is one sample)."""
    log2_eta = [optimum(filter_, ratio * math.sqrt(b), round(tokens / b)) for b in batches]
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
    _, mean, fluct = _run(filter_, y0, steps, np.array([eta]), trace=True)
    return SnrPath(mean[:, 0], fluct[:, 0])


def duration_steps(filter_: Filter, ratio: float, batches=(1, 2, 4), theta: float = LAG_TOLERANCE) -> int:
    """The shortest run K* = D / max(batches) with |`slope_lin` - 1/2| <= ``theta``: the first rung of a doubling
    ladder from the filter's memory 1 / (1 - slowest) that passes together with the next rung, bisected below it (the
    deviation is not monotone in K: it crosses 1/2 and returns)."""
    top = max(batches)

    def passes(k: int) -> bool:
        return abs(slope_lin(filter_, ratio, k * top, batches) - 0.5) <= theta

    high = math.ceil(1 / (1 - filter_.slowest))
    while not (passes(high) and passes(2 * high)):
        high *= 2
    low = high // 2
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if passes(mid) else (mid, high)
    return high


@dataclass(frozen=True)
class ResponseWindow:
    """A readout's 10% mean-response window in the filtered SNR rho s, for a generic and a rank-one signal direction;
    ``excess``: the measured slope excess outside it; ``basis``: what the numbers rest on."""
    generic: float
    rank_one: float
    excess: str
    basis: Stated


@dataclass(frozen=True)
class ResponseCondition:
    """One condition of the √(B/D) rule's linear-response reading; ``holds`` None: not evaluated (its statement says
    why)."""
    stated: Stated
    holds: bool | None


def response_conditions(filter_: Filter, training, window: ResponseWindow | None,
                        theta: float = LAG_TOLERANCE) -> tuple[ResponseCondition, ...]:
    """The lag / startup duration condition and the filtered-SNR window of a fixed-memory readout's √(B/D) rule at
    ``training`` (an `sde.TrainingScale`). At each corner of its ranges with B = B_max, the per-sample A / sigma
    (``mean_noise_ratio`` along A over the per-sample noise) sets K* (`duration_steps`), compared with the corner's
    shortest run D / B_max, and the SNR path is that run's at its optimum."""
    ranges = {axis: (low, high) for axis, low, high in training.axis_ranges}
    gap = training.mean_gradient - training.token_noise
    if training.mean_noise_ratio is None or not {"batch", "tokens"} | (gap.axes - {"batch"}) <= set(ranges):
        missing = Stated("linear-response duration", "The √(B/D) rule's lag and startup part is not evaluated: it "
                         "needs the base A / sigma and ranges for batch, tokens and every axis A / sigma moves along.")
        return (ResponseCondition(missing, None),)
    batches = ranges["batch"]
    rows, holds, peak, run_mean = [], True, 0.0, 0.0
    for point in itertools.product(*(ranges[a] for a in sorted(ranges))):
        corner = dict(zip(sorted(ranges), point))
        if corner["batch"] != batches[1]:
            continue
        ratio = training.mean_noise_ratio * gap.value({**corner, "batch": 1.0})
        shortest = corner["tokens"] / batches[1]
        needed = duration_steps(filter_, ratio, batches, theta)
        holds &= shortest >= needed
        path = snr_path(filter_, ratio * math.sqrt(batches[1]), round(shortest))
        peak, run_mean = max(peak, path.peak), max(run_mean, path.run_mean)
        rows.append(f"D = {corner['tokens']:g}: A / sigma {ratio:.3g}, K* = {needed} (K* (1 - beta) = "
                    f"{needed * (1 - filter_.slowest):.3g}), shortest run {shortest:g}")
    lag = Stated("linear-response duration",
                 "The √(B/D) exponent's lag and startup part, the exact linear-response fixed_tokens slope of the "
                 f"declared filter over B in [{batches[0]:g}, {batches[1]:g}] (`linear_lag.slope_lin`), is within "
                 f"{theta:g} of 1/2 for runs of at least K* steps at B_max: {'; '.join(rows)}.",
                 entails=(LINEAR_RESPONSE_QUADRATIC,))
    out = [ResponseCondition(lag, holds)]
    if window is not None:
        inside = run_mean <= window.rank_one
        reading = ("inside the rank-one window" if inside else "outside the rank-one window: the rule is a linear-"
                   f"response reading, its exponent off by {window.excess} there (measured, not derived)")
        snr = Stated("filtered-SNR response window",
                     "Along the optimum run at B_max the filtered SNR rho_t s_t (mean path and self-induced "
                     f"fluctuation, exact second moments) peaks at {peak:.3g} with run mean {run_mean:.3g}, against "
                     f"the readout's 10% mean-response window {window.generic:g} (generic direction) / "
                     f"{window.rank_one:g} (rank one): {reading}. How a window maps to a slope tolerance is not "
                     "derived (pro prompt P99).", entails=(window.basis,))
        out.append(ResponseCondition(snr, inside))
    return tuple(out)
