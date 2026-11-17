"""Whether a scale-invariant fixed-memory step's filtered state stays mean-dominant through the run (todo O10).

The lr = B/D rule of a fixed-memory readout at a dominant filtered mean (`sde.SPECTRAL_MEAN_DOMINATED_RESPONSE`) is
decided at the base ratio; the iterate then approaches W* and the force decays with it. Surrogate: the frozen
isotropic quadratic per entry in units sigma / (h sqrt(B)) (y_0 = A sqrt(B) / sigma, K = D / B steps), the declared
filter's output u of y + xi, and the step y <- y - eta u / ||u||_RMS. Over many entries ||u||_RMS concentrates on
sqrt((E u)^2 + Var u), so given it the run is linear and its mean / covariance recursion (`linear_lag`'s realisation) is
exact. Noise-dominant, it is `linear_lag`'s surrogate (lr ~ sqrt(B/D)); mean-dominant, the step moves eta along the
mean each step, so y_t = y_0 - eta t (linear in t, not exponential), eta* ~ y_0 / K, and lr ~ eta / y_0 ~ B/D (the
lr's x-units step is eta sigma / (h sqrt(B)) and y_0 ~ h sqrt(B) / sigma at a fixed offset). On the iso-horizon family
y_0^2 K is fixed, so the surrogate reads B/D only. The filtered SNR |E u| / sqrt(Var u) falls as y_t does; the reading
holds where it stays at least 1 (the boundary `TrainingScale._dominant` decides the base on) from the filter's startup
to the end of the run at the surrogate's optimal lr, at every corner of the ranges.
"""
from __future__ import annotations

import functools
import itertools
import math
from typing import NamedTuple

import numpy as np

from .assumptions import Stated
from .exponents import Mono
from .linear_filter import Filter
from .linear_lag import FINE, STEP_BUDGET, _realise, _step, numeric
from .response_correction import ResponseCondition, _corners, unread

DOMINANCE = 1.0                         # filtered |E u| / sqrt(Var u) at and above which the state is mean-dominant
SPAN = np.arange(-8.0, 12.01, 0.25)     # log2 (eta K / y_0) searched first; the optimum must be interior

NAME = "run-long mean dominance"
RUN_LONG_DOMINANCE = Stated(
    NAME,
    "The lr = B/D reading at a dominant filtered mean holds while the filtered state stays mean-dominant through the "
    "run: read on the RMS-normalised step's exact mean-field recursion on the frozen isotropic quadratic (the declared "
    "filter, state zero at init, the normaliser the RMS of the filtered state's mean and fluctuation, the lr optimal at "
    "each corner of the ranges; `run_dominance`); where it leaves dominance the optimal lr's local exponent in B/D "
    "is the recursion's, between 1 and 1/2. A spectral readout's per-direction dominance is a separate check, and the "
    "readout's constants (the polar factor passes part of the noise) are not read.")


class _Run(NamedTuple):
    loss: np.ndarray        # E y_K^2 / y_0^2 per grid point
    snr: np.ndarray         # (steps, grid): |E u_t| / sqrt(Var u_t)


def _run(filter_: Filter, y0: float, steps: int, log2_fraction: np.ndarray) -> _Run:
    """The recursion at eta = 2^``log2_fraction`` y_0 / K (module docstring)."""
    real = _realise(filter_)
    eta = 2.0 ** np.asarray(log2_fraction, dtype=float) * y0 / steps
    z = np.zeros((len(eta), len(real.noise)))
    z[:, 0] = y0
    cov = np.zeros((len(eta), len(real.noise), len(real.noise)))
    snr = np.empty((steps, len(eta)))
    with np.errstate(all="ignore"):
        for t in range(steps):
            mean = z @ real.p
            var = np.einsum("i,bij,j->b", real.p, cov, real.p) + real.a0 ** 2
            snr[t] = np.abs(mean) / np.sqrt(var)
            move, noise = _step(real, eta / np.sqrt(mean ** 2 + var))
            z = np.einsum("bij,bj->bi", move, z)
            cov = move @ cov @ np.swapaxes(move, 1, 2) + noise[:, :, None] * noise[:, None, :]
        loss = (z[:, 0] ** 2 + cov[:, 0, 0]) / y0 ** 2
    return _Run(np.where(np.isfinite(loss), loss, np.inf), snr)


class Optimum(NamedTuple):
    log2_lr: float          # log2 (eta* / y_0): the optimal lr up to a constant fixed along the family
    snr: float              # the least filtered SNR there, from the filter's startup (one memory) to the run's end


@functools.cache
def optimum(filter_: Filter, y0: float, steps: int) -> Optimum:
    """The surrogate's optimal eta (`SPAN`, then `FINE` about its best point) and the run's least SNR there."""
    loss = _run(filter_, y0, steps, SPAN).loss
    best = int(np.argmin(loss))
    if not 0 < best < len(SPAN) - 1:
        raise ValueError(f"y_0 {y0:g}, {steps} steps: the optimum is at the edge of log2 (eta K / y_0) in "
                         f"[{SPAN[0]:g}, {SPAN[-1]:g}]")
    grid = SPAN[best] + FINE
    run = _run(filter_, y0, steps, grid)
    i = int(np.argmin(run.loss))
    startup = min(steps - 1, math.ceil(1 / (1 - filter_.slowest)))
    return Optimum(float(grid[i] - math.log2(steps)), float(run.snr[startup:, i].min()))


class Corner(NamedTuple):
    batch: float            # the parameter's B (exposure applied)
    tokens: float           # its D
    y0: float               # A sqrt(B) / sigma there
    steps: int


def corners(training, exposure) -> list[Corner]:
    """Every (B, D) corner of ``training``'s ranges at the parameter's data (`response_correction._corners`)."""
    return [Corner(b, c.tokens, c.ratio * math.sqrt(b), round(c.shortest * c.batches[1] / b))
            for c in _corners(training, exposure) for b in sorted(set(c.batches))]


def local_exponents(filter_: Filter, points: list[Corner]) -> list[tuple[float, float, float]]:
    """(B/D from, B/D to, d log lr* / d log (B/D)) between consecutive distinct B/D of ``points``, largest first."""
    by_ratio = {}
    for p in points:
        by_ratio.setdefault(p.batch / p.tokens, optimum(filter_, p.y0, p.steps).log2_lr)
    ordered = sorted(by_ratio.items(), reverse=True)
    return [(r0, r1, (l0 - l1) / math.log2(r0 / r1)) for (r0, l0), (r1, l1) in itertools.pairwise(ordered)]


def _unevaluated(why: str) -> ResponseCondition:
    return ResponseCondition(Stated(NAME, f"Not evaluated: {why}."), None, f"not evaluated: {why}")


def run_dominance(filter_: Filter, training, exposure) -> ResponseCondition:
    """`RUN_LONG_DOMINANCE` at every corner of ``training``'s ranges (an `sde.TrainingScale` at the parameter's data,
    ``exposure`` its `sde.Exposure`): passed where the least SNR is at least `DOMINANCE` at each; either way the
    reading carries the recursion's local lr exponents in B/D (failed: the crossover between 1 and 1/2)."""
    why = unread(training, exposure)
    if why is None and training.displacement != Mono():
        why = "the surrogate reads a fixed offset |W0 - W*|, the displacement is stated to scale"
    if why is None and not numeric(filter_):
        why = f"the momentum filter {filter_} is not numeric at the base betas"
    points = [] if why else corners(training, exposure)
    if points and max(p.steps for p in points) > STEP_BUDGET:
        why = f"a corner runs {max(p.steps for p in points)} steps, past the {STEP_BUDGET} evaluated at rule time"
    if why is not None:
        return _unevaluated(why)
    try:
        least = {p: optimum(filter_, p.y0, p.steps).snr for p in points}
        exponents = local_exponents(filter_, points)
    except ValueError as refused:
        return _unevaluated(str(refused))
    holds = min(least.values()) >= DOMINANCE
    rows = [f"B = {p.batch:g}, D = {p.tokens:g}: {p.steps} steps, least filtered SNR {snr:.3g}"
            for p, snr in least.items()]
    rows += [f"lr exponent {e:.3f} for B/D from {r0:.3g} to {r1:.3g}" for r0, r1, e in exponents]
    span = (f"; the optimal lr's exponent in B/D reads {min(e for *_, e in exponents):.3f} to "
            f"{max(e for *_, e in exponents):.3f}" if exponents else "")
    reading = (f"B/D: mean-dominant through the run (least filtered SNR {min(least.values()):.3g}){span}" if holds else
               f"crossover: the filtered state leaves mean dominance within the run (least filtered SNR "
               f"{min(least.values()):.3g}){span}, between 1 and 1/2")
    return ResponseCondition(Stated(NAME, f"{RUN_LONG_DOMINANCE.statement} {'; '.join(rows)}."),
                             holds, reading)


def rule_condition(data, training, betas, exposure) -> ResponseCondition:
    """`run_dominance` on ``data``'s declared filter at the base ``betas`` (``data``: a `calculus.TransformRuleData`);
    not evaluated where a manifold renormalises the step (the surrogate's W* is unconstrained)."""
    if not data.own_readout:
        return _unevaluated("a manifold renormalises the step, so the unconstrained quadratic surrogate does not model "
                            "its run")
    try:
        filter_ = data.momentum_filter(betas)
    except (TypeError, NotImplementedError):
        filter_ = None
    return run_dominance(filter_, training, exposure)
