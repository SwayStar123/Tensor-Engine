"""Compounding rounding bias: a state stored in a low-precision format and updated in place by round-to-nearest-even,
whose rounding error keeps one sign along the path (Adam's moments, sums fed structured increments).

A format enters as a `Grid` (u, tiny), never by name. A state x and an input y >= 0 (Adam's v and g^2) under an EMA
with 1 - decay <= u/2 never decrease (`freezes`; below `frozen_below` in any format), rise only when y exceeds a band
above x (`rise_band`), stall below a constant y (`constant_level`: biased low) and ratchet above a noisy one
(`ratchet_path`: biased high). A zero state stays zero below `flush_gradient`, where an eps that rounds to zero
(`vanishes`) leaves a zero denominator. `exponents` and `onsets` carry the freeze, flush and eps conditions along the
engine's axes per parameter.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist

import numpy as np
from scipy import special

from .assumptions import Choice, Stated
from .calculus import Optimizer
from .exponents import Mono
from .parameterize import Gauge, MultiplierFree, parameterize
from .sde import B, D, TrainingScale, Undetermined
from .solve import Derivation

GAUSSIAN_GRADIENT = Stated("Gaussian gradient entries",
                           "Each gradient entry is a centred Gaussian of the stated variance, independent across "
                           "steps (`ratchet_drift`, `flushed_fraction`).")
MEAN_FIELD_RATCHET = Stated("mean-field ratchet",
                            "One entry's v follows its expected one-step rise from a grid point (`ratchet_path`); the "
                            "spread of v across entries of one variance and its off-grid mean are not modelled.")


def _floor_log2(x: Fraction) -> int:
    e = x.numerator.bit_length() - x.denominator.bit_length()
    return e - 1 if Fraction(2) ** e > x else e


@dataclass(frozen=True)
class Grid:
    """A binary floating-point grid: u = 2^-p for p significand bits (the implicit bit counted), ``tiny`` the smallest
    positive subnormal, so the smallest normal is tiny / (2u). Overflow is not modelled."""
    u: Fraction
    tiny: Fraction

    def spacing(self, x) -> Fraction:
        """The spacing at |x| (the one above a power of two)."""
        x = abs(Fraction(x))
        if x < self.tiny / (2 * self.u):
            return self.tiny
        return 2 * self.u * Fraction(2) ** _floor_log2(x)

    def round(self, x) -> Fraction:
        """``x`` rounded to nearest, ties to even."""
        x = Fraction(x)
        if x < 0:
            return -self.round(-x)
        s = self.spacing(x)
        q, r = divmod(x, s)
        return (q + 1) * s if 2 * r > s or (2 * r == s and q % 2) else q * s


class Execution(Choice):
    """How a stored EMA x <- decay x + gain y is evaluated: each op rounded to the compute grid, the result to the
    storage grid (torch's CPU kernels compute in fp32; tests check their vectorised body bit for bit: a bf16 ``add_``
    rounds alpha y to bf16 first on its last numel mod 32 entries)."""
    TWO_STEP = "two-step"    # x.mul_(decay); x.add_ / addcmul_(gain y): Adam's v in torch's for-loop and foreach paths
    LERP = "lerp"            # x.lerp_(y, gain) = x + gain (y - x): Adam's m in torch's for-loop and foreach paths
    ONE_STEP = "one-step"    # decay x + gain y rounded once to storage (the compute grid is not applied)


def ema_step(x, y, decay, gain, store: Grid, compute: Grid, execution: Execution) -> Fraction:
    """One stored step from the representable ``x``, with the coefficients the kernel applies (torch: ``mul_`` and
    ``lerp_`` take them in fp32, ``add_`` casts alpha to the state's dtype, ``addcmul_`` keeps its value in fp32;
    decay + gain != 1 then scales the stationary state by gain / (1 - decay))."""
    x, y, decay, gain = Fraction(x), Fraction(y), Fraction(decay), Fraction(gain)
    op = compute.round
    execution = Execution(execution)
    if execution is Execution.TWO_STEP:
        return store.round(op(store.round(op(decay * x)) + op(gain * y)))
    if execution is Execution.LERP:
        return store.round(op(x + op(gain * op(y - x))))
    return store.round(decay * x + gain * y)


def freezes(decay, u: Fraction) -> bool:
    """Whether no positive normal state can decrease under y >= 0: a decrease needs (1 - decay) x - gain y to reach half
    the spacing below x, which is >= u x / 2 (equal at a power of two, whose even significand keeps the tie). Below
    the normal range the spacing is tiny: see `frozen_below`."""
    return 1 - Fraction(decay) <= u / 2


def frozen_below(decay, tiny: Fraction) -> Fraction:
    """States below tiny / (2 (1 - decay)), which equals ``flush_gradient(1 - decay, tiny) ** 2``, cannot decrease
    under y >= 0 in any format: (1 - decay) x stays under half the spacing, which is >= tiny / 2."""
    return tiny / (2 * (1 - Fraction(decay)))


def rise_band(decay, gain, u: Fraction, execution: Execution) -> tuple[Fraction, Fraction]:
    """(lo, hi]: a frozen normal state x rises iff y / x exceeds a threshold in (lo, hi] set by x's position in its
    binade (hi at a power of two). Two-step: gain y > spacing(x) / 2; otherwise gain y - (1 - decay) x > it."""
    if not freezes(decay, u):
        raise ValueError(f"1 - decay = {1 - Fraction(decay)} exceeds u/2 = {u / 2}: the state is not frozen")
    leak = 0 if Execution(execution) is Execution.TWO_STEP else 1 - Fraction(decay)
    return (leak + u / 2) / Fraction(gain), (leak + u) / Fraction(gain)


def constant_level(y, decay, gain, store: Grid, compute: Grid, execution: Execution,
                   steps: int) -> tuple[Fraction, int]:
    """The state after ``steps`` steps of the constant input ``y`` from zero, and the step it stopped moving at
    (``steps`` if it still moves). Frozen two-step, away from ties: it stops at the first power of two 2^e with
    u 2^e >= gain y, so its ratio to y lies in [gain / u, 2 gain / u)."""
    x = Fraction(0)
    for t in range(1, steps + 1):
        nxt = ema_step(x, y, decay, gain, store, compute, execution)
        if nxt == x:
            return x, t - 1
        x = nxt
    return x, steps


def ratchet_drift(x: float, variance: float, gain: float, grid: Grid) -> float:
    """E[round(x + gain g^2) - x] for g ~ N(0, variance): the expected rise per step of a frozen two-step state on the
    grid point x (GAUSSIAN_GRADIENT). Each grid point above x is reached when x + gain g^2 passes the midpoint below
    it."""
    scale = gain * variance
    if scale == 0:
        return 0.0
    u, tiny = float(grid.u), float(grid.tiny)
    normal = tiny / (2 * u)
    total, point = 0.0, x
    while True:
        s = tiny if point < normal else 2 * u * 2.0 ** math.floor(math.log2(point))
        end = normal if point < normal else s / u
        points = point + s * np.arange(1, max(1, round((end - point) / s)) + 1)
        tails = special.erfc(np.sqrt(np.maximum(points - s / 2 - x, 0.0) / (2 * scale)))
        total += s * float(tails.sum())
        if tails[-1] < 1e-18:
            return total
        point = float(points[-1])


def ratchet_path(variances: Sequence[float], decay: float, gain: float, grid: Grid) -> list[float]:
    """A frozen two-step state's path from zero under per-step gradient variances (MEAN_FIELD_RATCHET)."""
    if not freezes(decay, grid.u):
        raise ValueError(f"1 - decay = {1 - decay} exceeds u/2 = {float(grid.u) / 2}: the state is not frozen")
    x, path = 0.0, []
    for variance in variances:
        x += ratchet_drift(x, variance, gain, grid)
        path.append(x)
    return path


def flush_gradient(gain, tiny: Fraction) -> float:
    """|g| at or below which a zero state stays zero: gain g^2 <= tiny / 2 rounds to zero (ties to even)."""
    return math.sqrt(tiny / (2 * Fraction(gain)))


def vanishes(eps, tiny: Fraction) -> bool:
    """Whether eps added to a zero denominator in the state's format rounds to zero (torch Adam's for-loop and foreach
    paths and EngineOptimizer add it in the state's dtype)."""
    return Fraction(eps) <= tiny / 2


def flushed_fraction(gradient_rms: float, gain, tiny: Fraction) -> float:
    """The fraction of entries whose first v stays zero (GAUSSIAN_GRADIENT)."""
    return math.erf(flush_gradient(gain, tiny) / (gradient_rms * math.sqrt(2)))


@dataclass(frozen=True)
class GroupExponents:
    """A parameter's exponents of the quantities `onsets` compares with a threshold."""
    freeze: Mono | Undetermined     # 1 - beta2
    flush: Mono | Undetermined      # one step's stored gradient RMS over the flush gradient: g (1 - beta2)^(1/2)
    eps: Mono | Undetermined        # eps over the flush gradient: eps (1 - beta2)^(1/2)
    assumes: tuple[Stated, ...] = ()


def _mono(scale, what: str) -> Mono | Undetermined:
    if scale is None:
        return Undetermined(f"{what}: none derived")
    return scale if isinstance(scale, (Mono, Undetermined)) else Undetermined(f"{what} is piecewise ({scale})")


def _sum(*parts: Mono | Undetermined) -> Mono | Undetermined:
    return next((p for p in parts if isinstance(p, Undetermined)), None) or sum(parts, Mono())


def exponents(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
              training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> dict[str, GroupExponents]:
    """Per trainable parameter whose update divides by a running second moment, from `parameterize`. One step's stored
    gradient is the effective gradient times the gauge's multiplier, times the minibatch mean's root second moment
    when ``training`` is given (without it no exponent carries batch or tokens)."""
    rules = parameterize(d, optimizer, gauge, training)
    out = {}
    for name, rule in rules.items():
        r = d.params[name]
        if rule.lr is None or not optimizer.second_moment_normalised(r.param, r.geometry):
            continue
        gradient = _sum(r.grad, _mono(rule.multiplier, f"{name}: multiplier"))
        assumes = [GAUSSIAN_GRADIENT, *rule.assumes]
        if training is not None:
            scale = training[name] if isinstance(training, Mapping) else training
            exposure = rule.exposure.scale
            _, b, dominance, error = scale.moments(batch=B + exposure, tokens=D + exposure, require_first=False)
            gradient = _sum(gradient, Undetermined(error) if error else b)
            assumes.append(dominance)
        decay = _mono(rule.one_minus_beta2, f"{name}: 1 - beta2")
        half = decay if isinstance(decay, Undetermined) else decay / 2
        out[name] = GroupExponents(decay, _sum(gradient, half), _sum(_mono(rule.eps, f"{name}: eps"), half),
                                   tuple(dict.fromkeys(assumes)))
    return out


@dataclass(frozen=True)
class Base:
    """A parameter's values at the base sizes, supplied by the caller."""
    one_minus_beta2: float
    gradient_rms: float
    eps: float


def onsets(e: GroupExponents, base: Base, sizes: Mapping[str, float], grid: Grid,
           level: float) -> dict[str, dict[str, float | Undetermined | None]]:
    """Per condition and axis, the size (others at base) where it is met; None where it does not move along the axis.
    ``freeze``: 1 - beta2 = u/2, below which normal v can no longer decrease. ``flush``: a fraction ``level`` of first v
    entries stays zero (v ~ g^2 is then also under `frozen_below`). ``eps``: eps equals the flush gradient; below it a
    flushed entry's step m / eps exceeds lr."""
    flush = flush_gradient(base.one_minus_beta2, grid.tiny)
    conditions = {"freeze": (e.freeze, base.one_minus_beta2, float(grid.u) / 2),
                  "flush": (e.flush, base.gradient_rms / flush, 1 / NormalDist().inv_cdf((1 + level) / 2)),
                  "eps": (e.eps, base.eps / flush, 1.0)}
    out = {}
    for name, (exponent, value, threshold) in conditions.items():
        out[name] = {}
        for axis, size in sizes.items():
            if isinstance(exponent, Undetermined):
                out[name][axis] = exponent
                continue
            power = exponent.get(axis)     # 0 for an axis the monomial lacks
            out[name][axis] = None if power == 0 else size * (threshold / value) ** (1 / float(power))
    return out
