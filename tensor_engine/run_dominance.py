"""Whether a normalised fixed-memory step's lr ~ B/D reading at a dominant filtered mean holds through the run, and the
lr exponent its surrogate reads where it does not.

At a dominant mean the rule is lr = h - r: the update ~ h = B/D on the iso-horizon family. A normalised step moves a
fixed distance per step there, so the iterate approaches W* linearly in t and the force decays with it: a run that
starts mean-dominant can end noise-dominant, and through that crossover no single exponent holds (P125 claim 5). The
exponent is read per corner of the declared box as the least-squares slope of log2 (eta* / y_0) on log2 (B/D) over
points inside it, on a surrogate run of the frozen isotropic quadratic g = h (W - W*) + sigma xi (units sigma / (h
sqrt(B)) per entry, y_0 = A sqrt(B) / sigma; eta / y_0 is the lr over the offset's RMS, which is fixed).

A spectral readout (`SpectralReadout`) runs P125 (15.1) per singular direction of W0 - W* (`SpectralReadout.profile`),
per step with its filter's lag: the filtered mean f = sum_j h_j y(t - j) (zero state before step 0), the step's mean
eta phi_k (`orthogonalised_mean.expected_step` at theta = |f| over the filtered noise s), and the iterate's
fluctuation per entry, isotropic, on `linear_lag`'s exact linear recursion with gain eta rho / s and a white remainder
(E||Phi||^2 - ||E Phi||^2) / (n m) - rho^2 of the step's variance (`orthogonalised_mean.second_moment`); rho is the
restoring rate (phi_i + phi_j) / (theta_i + theta_j) averaged over the n m entry directions (the polar factor's
Frechet derivative on the antisymmetric pairs, chi in the linear limit), s^2 the filtered noise's plus that
fluctuation's. eta* minimises the final loss sum_k y_k(T)^2 + n m Var among runs whose mean iterate does not pass W*
along the offset (`spectral_optimum`: at a dominant mean the arrival cusp, else the final-loss optimum). An entrywise
readout reads `linear_lag`'s RMS-normalised run at its arrival cusp, the best run whose mean iterate does not pass W*
(`linear_lag.optimum`).
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .assumptions import Stated
from .calculus import FLAT_SPECTRUM, FULL_RANK_GRADIENT
from .exponents import Mono
from .linear_filter import Filter
from .linear_lag import SLOPE_TOLERANCE, STEP_BUDGET, numeric, optimum, realise
from .newton_schulz import Orthogonaliser
from .orthogonalised_mean import Spectrum, expected_step, second_moment
from .response_correction import ResponseCondition, at_data, box_corners, declared_filter, ranges_of, unread

NAME = "run-long mean dominance"
FACTORS = (1, 2, 4)         # the slope's points from each corner into the box, as `linear_lag.slope_lin`'s batches
MEMORIES = 1                # adopted: a slope point's least run, in filter memories (`duration_ladder`'s bottom)
GRID = 16                   # phi is read at theta / s rounded to 1 / GRID octave (cached across runs)
FLOOR = -8                  # below 2^FLOOR theta / s a direction's phi is read linear in theta
COARSE = np.arange(-10, 4.01, 0.5)      # log2 eta about the mean-dominant move y_0 sqrt(max(n, m)) / T
FINE = np.arange(-4, 5) / 8             # then about the best coarse point
DENSE = np.arange(-16, 17) / 128        # then about the best fine point, its least point (no fit: the loss can kink)
CUSP = 1 / 1024                         # the arrival cusp's bisection width, in octaves
EXPONENTS = (Fraction(1), Fraction(1, 2))   # what a reading within the tolerance emits: the mean- and noise-dominant
SHIFT_STEP = 0.05           # (14.4)'s central difference in log (B/D)

RUN_LONG_DOMINANCE = Stated(
    NAME,
    "The update ~ B/D reading at a dominant mean must hold through the run, as the force decays when the iterate "
    "relaxes. Read on `run_dominance`'s surrogate run of the frozen isotropic quadratic (a spectral readout: P125 "
    "(15.1) per singular direction, the offset's spectrum taken as the gradient's stated one, "
    "`orthogonal_flat_spectrum`, flat over min(n, m) at the base shape, since the gradient is its mean there; an "
    "entrywise one: the RMS-normalised recursion). Its lr optimum's exponent in B/D at each corner, from points inside "
    "the declared box of at least one filter memory, is within the slope tolerance of 1; else within it of 1/2, which "
    "is emitted; else the lr is undetermined, with the corners' interval and P125 (14.4)'s drift calibration at init. "
    "The tolerance bounds the surrogate's exponent, not the executed one: the spectral surrogate's corner exponents "
    "are within 0.031 of the shipped optimizer's final-loss optimum (32x32 flat and rank-one offsets; the quintic, "
    "normalised or not, and the polar factor) and within 0.07 of P125's executed run at its first octave (findings "
    "2026-11-17). Not validated on a "
    "decaying spectrum: on a four-block k^-1 profile it misses P125's late exponents by up to 0.37 (the rule reads "
    "only the flat one). The readout's constants are not read.")


@dataclass(frozen=True)
class SpectralReadout:
    """What the spectral surrogate reads of a readout: its orthogonaliser, base shape and the offset W0 - W*'s singular
    values (``profile``, RMS 1 per entry), and whether the step is rescaled to sqrt(min(n, m)) after its map
    (``normalised``: a sphere's normalised step, its norm concentrated at E ||Phi||)."""
    orthogonaliser: Orthogonaliser
    rows: int
    cols: int
    profile: tuple[float, ...]
    normalised: bool = False

    def __post_init__(self):
        profile = np.asarray(self.profile, dtype=float)
        if profile.shape != (min(self.rows, self.cols),) or (profile < 0).any() or not profile.any():
            raise ValueError("the profile holds min(rows, cols) nonnegative singular values, not all zero")
        object.__setattr__(self, "profile", tuple(profile * math.sqrt(self.rows * self.cols / (profile @ profile))))

    @functools.cached_property
    def groups(self) -> tuple[np.ndarray, np.ndarray]:
        """The profile's distinct values and multiplicities: equal singular values stay equal along the run."""
        values, counts = np.unique(self.profile, return_counts=True)
        return values, counts.astype(float)


@dataclass(frozen=True)
class RunLong(ResponseCondition):
    """`RUN_LONG_DOMINANCE`'s reading: ``interval``, the corners' exponents' least and largest; ``exponent``, the one
    the rule emits (None: undetermined, ``why``); ``drift``, P125 (14.4)'s range over the corners (spectral only)."""
    interval: tuple[float, float] | None = None
    exponent: Fraction | None = None
    drift: tuple[float, float] | None = None
    why: str | None = None


def _unevaluated(why: str) -> RunLong:
    return RunLong(Stated(NAME, f"Not evaluated: {why}."), None, f"not evaluated: {why}")


def spectral_readout(data) -> SpectralReadout | str:
    """``data``'s (a `calculus.TransformRuleData`) `SpectralReadout` at its base shape, its offset flat over min(n, m)
    where the rule states a flat gradient spectrum and no counted rank below the fans; else why none."""
    rules = data.transform.singular_value_rules()
    orthogonaliser = next((o for o in Orthogonaliser if rules is not None and o.rules is rules), None)
    if orthogonaliser is None:
        return "its singular-value map is not one `orthogonalised_mean` reads"
    if data.base_shape is None:
        return "the base shape, which the spectral surrogate runs at, is not known"
    stated = tuple(data.transform.assumes)
    if FLAT_SPECTRUM not in stated or any(s.counted_rank and s != FULL_RANK_GRADIENT for s in stated):
        return ("the rule states no flat gradient spectrum over min(n, m) (`orthogonal_flat_spectrum` without a "
                "counted rank below the fans), which the surrogate reads as the offset's")
    rows, cols = data.base_shape
    return SpectralReadout(orthogonaliser, rows, cols, (1.0,) * min(rows, cols))


@functools.cache
def _response(readout: SpectralReadout, key: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, float | None, float]:
    """(theta / s, phi per group, null slope, E ||Phi||^2) at the groups' theta / s = 2^(key / GRID) (key None: 0)."""
    counts = readout.groups[1].astype(int)
    unit = np.array([0.0 if k is None else 2.0 ** (k / GRID) for k in key])
    spectrum = Spectrum(np.repeat(unit, counts), readout.rows, readout.cols, 1.0)
    step = expected_step(spectrum, readout.orthogonaliser)
    starts = np.cumsum(counts) - counts
    phi, null, power = step.phi[starts], step.null_slope, second_moment(spectrum, readout.orthogonaliser)
    if readout.normalised:
        scale = math.sqrt(min(readout.rows, readout.cols) / power)
        phi, null, power = phi * scale, None if null is None else null * scale, float(min(readout.rows, readout.cols))
    return unit, phi, null, power


def _step(readout: SpectralReadout, d: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(phi per group, restoring rate rho, white variance per entry) at theta / s = ``d`` per group: phi at d rounded
    to its `GRID` point, linear in d below 2^`FLOOR`. rho takes the antisymmetric secant on every entry direction; the
    symmetric divided differences (f_i - f_j) / (s_i - s_j) and f' (0 for a saturated polar factor) are not read, so
    rho can be up to 2x large where the mean dominates (part of the measured error). The white remainder, negative
    only by the equivalent's error or that excess, is cut at 0."""
    counts = readout.groups[1]
    positive = d > 0
    key = tuple(int(max(round(GRID * math.log2(x)), GRID * FLOOR)) if p else None for x, p in zip(d, positive))
    unit, phi, null, power = _response(readout, key)
    small = positive & (d < 2.0 ** FLOOR)
    phi = np.where(small, phi * d / np.where(small, unit, 1), phi)
    rows, cols = readout.rows, readout.cols
    null = 0.0 if null is None else null        # None: no null direction, so the masked branch is never read
    with np.errstate(invalid="ignore", divide="ignore"):
        pair = np.where(positive[:, None] | positive[None, :], (phi[:, None] + phi) / (d[:, None] + d), null)
        single = np.where(positive, phi / d, null)
    rho = (counts @ pair @ counts + abs(rows - cols) * counts @ single) / (rows * cols)
    white = max((power - counts @ phi ** 2) / (rows * cols) - rho * rho, 0.0)
    return phi, rho, white


def _final_loss(filter_: Filter, readout: SpectralReadout, y0: float, steps: int, log2_eta: np.ndarray) -> np.ndarray:
    """The spectral surrogate's final loss over the initial one per log2 eta (module docstring); inf where the mean
    iterate passes W* along the offset or the run overflows (diverged)."""
    real = realise(filter_)
    values, counts = readout.groups
    eta = 2.0 ** np.asarray(log2_eta, dtype=float)
    size = len(real.noise)
    mean = np.zeros((len(eta), size, len(values)))
    mean[:, 0] = y0 * values
    cov = np.zeros((len(eta), size, size))
    first = np.eye(size)[0]
    passed = np.zeros(len(eta), dtype=bool)
    with np.errstate(all="ignore"):
        for _ in range(steps):
            noise = np.sqrt(np.einsum("i,bij,j->b", real.p, cov, real.p) + real.a0 ** 2)
            filtered = np.einsum("i,bik->bk", real.q, mean)
            gain, move, white = np.zeros(len(eta)), np.zeros((len(eta), len(values))), np.zeros(len(eta))
            for b in np.flatnonzero(np.isfinite(noise) & np.isfinite(filtered).all(axis=1)):
                phi, rho, white[b] = _step(readout, np.abs(filtered[b]) / noise[b])
                gain[b], move[b] = eta[b] * rho / noise[b], eta[b] * np.sign(filtered[b]) * phi
            transition = real.move - gain[:, None, None] * np.outer(first, real.p)
            column = real.noise - gain[:, None] * real.a0 * first
            cov = transition @ cov @ np.swapaxes(transition, 1, 2) + column[:, :, None] * column[:, None, :]
            cov[:, 0, 0] += eta * eta * white
            mean = np.einsum("ij,bjk->bik", real.move, mean)
            mean[:, 0] -= move
            passed |= mean[:, 0] @ (counts * values) < 0      # along the offset W0 - W*
        loss = (mean[:, 0] ** 2) @ counts + readout.rows * readout.cols * cov[:, 0, 0]
    return np.where(np.isfinite(loss) & ~passed, loss, np.inf) / (y0 * y0 * readout.rows * readout.cols)


@functools.cache
def spectral_optimum(filter_: Filter, readout: SpectralReadout, y0: float, steps: int) -> float:
    """log2 eta* of the spectral surrogate: the least final loss among runs whose mean iterate does not pass W*
    along the offset W0 - W* (past that a near-deterministic run overshoots W* on its filter's lag and its loss
    oscillates in eta, with spurious minima): the least `DENSE` point about the best `FINE` one about the best
    `COARSE` one (a parabola's vertex is biased where the loss is asymmetric or kinks), or, where the loss falls up to
    the passing boundary (bisected to `CUSP` octave), that boundary: at a dominant mean the arrival cusp
    (deterministic; cached)."""
    if steps < 1:
        raise ValueError(f"a run of {steps} steps has no optimum")
    coarse = COARSE + math.log2(y0 * math.sqrt(max(readout.rows, readout.cols)) / steps)

    def loss(log2_eta):
        return _final_loss(filter_, readout, y0, steps, np.atleast_1d(log2_eta))
    try:
        best = int(np.argmin(loss(coarse)))
        if not 0 < best < len(coarse) - 1:
            raise ValueError(f"optimum at the edge of log2 eta in [{coarse[0]:.3g}, {coarse[-1]:.3g}]")
        grid = coarse[best] + FINE
        found = np.log(loss(grid))
        i = int(np.argmin(found))
        top = math.inf                                              # the passing boundary, where bisected
        if i + 1 < len(grid) and not np.isfinite(found[i + 1]):     # passing begins past it: is the cusp the least?
            low, high = grid[i], grid[i + 1]
            while high - low > CUSP:
                middle = (low + high) / 2
                low, high = (middle, high) if np.isfinite(loss(middle)[0]) else (low, middle)
            grid = np.linspace(grid[max(i - 1, 0)], low, len(FINE))
            found = np.log(loss(grid))
            i = int(np.argmin(found))
            if i == len(grid) - 1:
                return float(low)
            top = low
        dense = np.unique(np.minimum(grid[i] + DENSE, top))
        j = int(np.argmin(loss(dense)))
        if j == 0 or j == len(dense) - 1 and dense[j] != top:
            raise ValueError(f"the least point at the edge of log2 eta in [{dense[0]:.3g}, {dense[-1]:.3g}]")
        return float(dense[j])
    except ArithmeticError as failed:      # the deterministic equivalent at a state the run reaches
        raise ValueError(f"the surrogate's response: {failed}") from None


def drift_calibration(filter_: Filter, readout: SpectralReadout, y0: float) -> float:
    """P125 (14.4) at the base state: 1 - rho a'(rho) / (2 a), a the weighted response sum phi_k theta_k / sum theta_k
    at the stationary filtered state (amplification sum h / sqrt(sum h^2)) with the per-step ratio y_0, rho ~ (B/D)^1/2
    (a central difference); the exponent a drift calibration at init reads, not the run's."""
    def response(log_ratio):
        theta = filter_.amplification * y0 * math.exp(log_ratio / 2) * np.asarray(readout.profile)
        return expected_step(Spectrum(theta, readout.rows, readout.cols, 1.0), readout.orthogonaliser).weighted_response
    return 1 + (math.log(response(-SHIFT_STEP)) - math.log(response(SHIFT_STEP))) / (2 * SHIFT_STEP)


def _slope_points(corner: dict, ranges: dict) -> list[dict]:
    """The slope's points from ``corner`` inside the box: B times `FACTORS` into the batch range (up from its low end,
    down from its high one) that fit in it, else D into the tokens range; empty where neither has a range."""
    for axis in ("batch", "tokens"):
        low, high = ranges[axis]
        if low < high:
            up = corner[axis] == low
            points = [{**corner, axis: corner[axis] * f if up else corner[axis] / f} for f in FACTORS]
            return [p for p in points if low <= p[axis] <= high]
    return []


class _Point:
    """A point of the ranges at the parameter's data: its y_0, steps and raw B/D."""

    def __init__(self, training, exposure, point: dict):
        share, ratio = at_data(training, exposure, point)
        self.y0, self.steps = ratio * math.sqrt(share * point["batch"]), round(point["tokens"] / point["batch"])
        self.batch_per_token = point["batch"] / point["tokens"]


def _exponent(filter_: Filter, readout: SpectralReadout | None, points: list[_Point]) -> float:
    """The least-squares slope of log2 (eta* / y_0) on log2 (B/D) over ``points``."""
    update = [(optimum(filter_, p.y0, p.steps, rms=True) if readout is None else
               spectral_optimum(filter_, readout, p.y0, p.steps)) - math.log2(p.y0) for p in points]
    return float(np.polyfit([math.log2(p.batch_per_token) for p in points], update, 1)[0])


def _span(values) -> str:
    low, high = min(values), max(values)
    return f"{low:.3f}" if f"{low:.3f}" == f"{high:.3f}" else f"{low:.3f} to {high:.3f}"


def run_dominance(filter_: Filter | None, training, exposure, readout: SpectralReadout | None = None,
                  theta: float = SLOPE_TOLERANCE) -> RunLong:
    """`RUN_LONG_DOMINANCE` at every corner of ``training``'s ranges (an `sde.TrainingScale` at the parameter's data,
    ``exposure`` its `sde.Exposure`) on the spectral surrogate of ``readout`` (None: the entrywise one): passed where
    each corner's exponent is within ``theta`` of 1; failed otherwise, emitting 1/2 where every corner is within
    ``theta`` of it, else undetermined."""
    why = unread(training, exposure)
    if why is None and training.displacement != Mono():
        why = "the surrogate reads a fixed offset |W0 - W*|, the displacement is stated to scale"
    if why is None and not numeric(filter_):
        why = f"the momentum filter {filter_} is not numeric at the base betas"
    ranges = {} if why else ranges_of(training)
    corners = [] if why else box_corners(training)
    slopes = [[_Point(training, exposure, p) for p in _slope_points(c, ranges)] for c in corners]
    if why is None and any(len(points) < 2 for points in slopes):
        why = "the box has no batch or tokens range to read a slope in (a single B/D)"
    shortest = math.ceil(MEMORIES / (1 - filter_.slowest)) if why is None else 0
    steps = [p.steps for points in slopes for p in points]
    if why is None and min(steps) < shortest:
        why = f"a slope point runs {min(steps)} steps, under one filter memory ({shortest})"
    if why is None and max(steps) > STEP_BUDGET:
        why = f"a slope point runs {max(steps)} steps, past the {STEP_BUDGET} evaluated at rule time"
    if why is not None:
        return _unevaluated(why)
    try:
        exponents = [_exponent(filter_, readout, points) for points in slopes]
    except ValueError as refused:
        return _unevaluated(str(refused))
    drift = None if readout is None else [drift_calibration(filter_, readout, points[0].y0) for points in slopes]
    what = "arrival cusp's" if readout is None else "optimum's"
    calibrations = [""] * len(exponents) if drift is None else [f", (14.4) at init {d:.3f}" for d in drift]
    rows = [f"{', '.join(f'{a} {v:g}' for a, v in c.items())}: {what} exponent {e:.3f}{d}"
            for c, e, d in zip(corners, exponents, calibrations)]
    interval = (min(exponents), max(exponents))
    emitted = next((e for e in EXPONENTS if all(abs(x - e) <= theta for x in exponents)), None)
    holds = emitted == 1
    calibration = "" if drift is None else f"; P125 (14.4) at init, a drift calibration: {_span(drift)}"
    reading = (f"B/D to {theta:g}: {what} exponent {_span(exponents)}" if holds else
               f"crossover: {what} exponent {_span(exponents)}"
               + (f", within {theta:g} of {emitted}: lr ~ (B/D)^{emitted}" if emitted else
                  f", outside {theta:g} of 1 and 1/2: no single exponent holds (P125 claim 5)") + calibration)
    why = None if emitted else f"run-long mean dominance: {reading}"
    return RunLong(Stated(NAME, f"{RUN_LONG_DOMINANCE.statement} {'; '.join(rows)}."), holds, reading,
                   max(exponents, key=lambda e: abs(e - 1)), interval, emitted,
                   None if drift is None else (min(drift), max(drift)), why)


def rule_condition(data, training, betas, exposure) -> RunLong:
    """`run_dominance` on ``data``'s (a `calculus.TransformRuleData`) declared filter at the base ``betas``, on its
    spectral surrogate where its readout is spectral (`spectral_readout`; not evaluated where it has none); not
    evaluated where a constraint retracts the step."""
    if data.manifold is not None:
        return _unevaluated(f"the {data.manifold.description} retracts the step: the run needs a surrogate on that "
                            "constraint set (the sphere's: P125 Q3), which the flat recursion is not")
    readout = None if data.entrywise else spectral_readout(data)
    if isinstance(readout, str):
        return _unevaluated(readout)
    return run_dominance(declared_filter(data, betas), training, exposure, readout)
