"""Compounding rounding bias: a state stored in a low-precision format and updated in place by round-to-nearest-even,
whose rounding error keeps one sign along the path (Adam's moments, weights under steady steps, long sums).

A format enters as a `Grid` (u, tiny), never by name. A state x and an input y >= 0 (Adam's v and g^2) under an EMA
with 1 - decay <= u/2 never decrease (`freezes`; below `frozen_below` in any format), rise only when y exceeds a band
above x (`rise_band`), stall below a constant y (`constant_level`: biased low) and ratchet above a noisy one
(`ratchet_path`: biased high). A zero state stays zero below `flush_gradient`, where an eps that rounds to zero
(`vanishes`) leaves a zero denominator. decay = gain = 1 is a plain stored add: a weight under its step or a gradient
accumulator under micro-batches. An increment realises `rounded_mean` (structured: rounded to the spacing every step,
so 0 below half a spacing and up to 2x below one; noise dithers it back to unbiased), so a weight's effective lr is
biased by `update_bias` and a long sum follows `accumulation_path`. The feedback on a quadratic: GD stalls or keeps a
period-2 oscillation within `residual_deviation` of the optimum (a loss floor, never a blow-up). `exponents` and
`onsets` carry the freeze, flush, eps, update-stall and accumulation-stall conditions along the engine's axes per
parameter.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist

import numpy as np
from scipy import special

from .assumptions import (GAUSSIAN_GRADIENT_ENTRIES, GAUSSIAN_WEIGHTS, MEAN_FIELD_RATCHET, MEAN_FIELD_SUM,
                          STRUCTURED_STEP, Choice, Stated)
from .calculus import Optimizer
from .exponents import Mono
from .parameterize import Gauge, MultiplierFree, parameterize
from .sde import B, D, TrainingScale, Undetermined
from .solve import Derivation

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
    grid point x (GAUSSIAN_GRADIENT_ENTRIES). Each grid point above x is reached when x + gain g^2 passes the
    midpoint below it."""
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


def rounded_mean(mean: float, sd: float, spacing: float, settled: bool = False) -> float:
    """E[round(x + y) - x] for y ~ N(mean, sd^2) from a grid point x of a uniform grid (exact while x + y stays in x's
    binade). With q = mean / spacing, sd = 0 gives round(q) spacings, except at a tie q = k + 1/2: k or k + 1 by x's
    parity, so k + 1/2 on average over parities, but the step lands on an even point and a structured walk's later
    steps (``settled``) take round-half-even(q) (0 at q = 1/2: a stall after one step). Below sd = spacing / 4 the sum
    over grid points within 12 sd; above it the sawtooth's Fourier series, harmonic j damped by
    exp(-2 (pi j sd / spacing)^2) (sd >~ spacing / 2 leaves it unbiased). Each has <= 11 terms there (24 sd / spacing
    + 5 points, 1.5 spacing / sd + 2 harmonics: equal at 1/4) and drops a tail below e^-44 of a spacing."""
    whole = round(mean / spacing)
    frac = mean / spacing - whole    # exact: the series and the sum need only the offset from a grid point
    if sd == 0:
        return spacing * (frac + whole if abs(frac) == 0.5 and not settled else whole)
    s = sd / spacing
    if s < 0.25:
        k = np.arange(math.floor(frac - 12 * s) - 1, math.ceil(frac + 12 * s) + 2)
        mass = special.ndtr((k + 0.5 - frac) / s) - special.ndtr((k - 0.5 - frac) / s)
        return spacing * (whole + float(k @ mass))
    j = np.arange(1, math.ceil(1.5 / s) + 2)
    harmonics = (-1.0) ** (j + 1) * np.sin(2 * math.pi * j * frac) * np.exp(-2 * (math.pi * j * s) ** 2) / j
    return spacing * (whole + frac - float(harmonics.sum()) / math.pi)


def update_bias(step: float, weight_rms: float, grid: Grid, sd: float = 0.0, settled: bool = False) -> float:
    """Realised over intended mean change of weight entries ~ N(0, weight_rms^2) (GAUSSIAN_WEIGHTS) under one stored
    step N(step, sd^2): `rounded_mean` at each binade's spacing, weighted by the binade's mass (``settled``: a later
    step of a structured walk). Structured (sd = 0), a binade's factor is round(r) / r for r = |step| / spacing: 0
    below r = 1/2 (the entry stalls), up to 2 below 1, within 1 +- 1 / (2r) beyond (ties: `rounded_mean`). Entries
    within |step| of a binade's foot (a fraction ~ 2ur of them) cross into the finer binade below; they are not
    modelled."""
    top = math.ceil(math.log2(weight_rms)) + 7
    edges = 2.0 ** np.arange(top - 60, top + 1)
    mass = -np.diff(special.erfc(edges / (weight_rms * math.sqrt(2))))
    realised = [rounded_mean(step, sd, float(grid.spacing(edge)), settled) for edge in edges[:-1]]
    return float(mass @ realised) / step


def accumulation_path(mean: float, sd: float, count: int, grid: Grid) -> list[float]:
    """A stored sum of ``count`` increments N(mean, sd^2) from zero (MEAN_FIELD_SUM; settled: zero is even). Its
    sd -> 0 limit stops where `constant_level` with decay = gain = 1 (the exact structured sum) does, to within a step:
    once the spacing passes 2 |mean|, after [1/u, 2/u) increments, without the sub-spacing offsets a crossing into a
    coarser binade leaves."""
    total, path = 0.0, []
    for _ in range(count):
        total += rounded_mean(mean, sd, float(grid.spacing(total)), settled=True)
        path.append(total)
    return path


def residual_deviation(margin: float) -> float:
    """The largest deviation from a quadratic's optimum, in spacings of its binade, that stored round-to-nearest GD at
    margin m = lr sharpness / 2 in (0, 1) does not reduce. A deviation of k spacings steps round(2mk) of them, the
    quantised factor f = round(2mk) / (2mk) of `update_bias` with r = 2mk: it stalls (f = 0) iff 2mk < 1/2 and keeps
    a period-2 oscillation (m f >= 1: the stability edge lr sharpness < 2 moved to < 2 / f) only if
    k <= 1 / (4 (1 - m)), and for an optimum on the grid (integer k) iff, ties aside. Larger deviations contract, as f -> 1 with k: the bias never blows the run up but leaves a loss floor
    of sharpness / 2 (bound spacing)^2, steepest toward the edge. Sharpness and margin are the caller's constants."""
    if not 0 < margin < 1:
        raise ValueError(f"margin {margin} outside (0, 1): GD on the quadratic is unstable in exact arithmetic")
    return 1 / (4 * min(margin, 1 - margin))


def flush_gradient(gain, tiny: Fraction) -> float:
    """|g| at or below which a zero state stays zero: gain g^2 <= tiny / 2 rounds to zero (ties to even)."""
    return math.sqrt(tiny / (2 * Fraction(gain)))


def vanishes(eps, tiny: Fraction) -> bool:
    """Whether eps added to a zero denominator in the state's format rounds to zero (torch Adam's for-loop and foreach
    paths and EngineOptimizer add it in the state's dtype)."""
    return Fraction(eps) <= tiny / 2


def flushed_fraction(gradient_rms: float, gain, tiny: Fraction) -> float:
    """The fraction of entries whose first v stays zero (GAUSSIAN_GRADIENT_ENTRIES)."""
    return math.erf(flush_gradient(gain, tiny) / (gradient_rms * math.sqrt(2)))


@dataclass(frozen=True)
class GroupExponents:
    """A parameter's exponents of the quantities `onsets` compares with a threshold (None: no running second moment)."""
    update: Mono | Undetermined     # one stored step entry over the stored weight RMS: lr |step| / |w|
    accumulate: Mono                # one micro-batch's share of the step, 1 / M = b / B at a fixed micro-batch b
    freeze: Mono | Undetermined | None     # 1 - beta2
    flush: Mono | Undetermined | None      # one step's stored gradient RMS over the flush gradient: g (1 - beta2)^(1/2)
    eps: Mono | Undetermined | None        # eps over the flush gradient: eps (1 - beta2)^(1/2)
    assumes: tuple[Stated, ...] = ()


def _mono(scale, what: str) -> Mono | Undetermined:
    if scale is None:
        return Undetermined(f"{what}: none derived")
    return scale if isinstance(scale, (Mono, Undetermined)) else Undetermined(f"{what} is piecewise ({scale})")


def _sum(*parts: Mono | Undetermined) -> Mono | Undetermined:
    return next((p for p in parts if isinstance(p, Undetermined)), None) or sum(parts, Mono())


def _update(name: str, rule, r, optimizer: Optimizer, gradient: Mono | Undetermined) -> Mono | Undetermined:
    """lr times the transform's entry at the stored gradient, over the stored init RMS."""
    if rule.init_std is None:
        return Undetermined(f"{name}: zero init; a structured walk from zero stalls after [1/u, 2/u) steps "
                            "(`constant_level` with decay = gain = 1)")
    if optimizer.manifold_for(r.param, r.geometry) is not None:
        return Undetermined(f"{name}: a manifold step; its retraction's rounding is not modelled")
    if isinstance(gradient, Undetermined):
        return gradient
    entry = optimizer.transform_for(r.param, r.geometry).entry(gradient, r.geometry.read_fan_in, r.param.fan_out)
    weight = _mono(rule.init_std, f"{name}: init")
    return _sum(_mono(rule.lr, f"{name}: lr"), entry, weight if isinstance(weight, Undetermined) else -weight)


def exponents(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
              training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> dict[str, GroupExponents]:
    """Per trainable parameter, from `parameterize`. One step's stored gradient is the effective gradient times the
    gauge's multiplier, times the minibatch mean's root second moment when ``training`` is given (without it no
    exponent carries batch or tokens but ``accumulate``)."""
    rules = parameterize(d, optimizer, gauge, training)
    out = {}
    for name, rule in rules.items():
        r = d.params[name]
        if rule.lr is None:
            continue
        gradient = _sum(r.grad, _mono(rule.multiplier, f"{name}: multiplier"))
        assumes = [GAUSSIAN_WEIGHTS, STRUCTURED_STEP, *rule.assumes]
        if training is not None:
            scale = training[name] if isinstance(training, Mapping) else training
            exposure = rule.exposure.scale
            _, b, dominance, error = scale.moments(batch=B + exposure, tokens=D + exposure, require_first=False)
            gradient = _sum(gradient, Undetermined(error) if error else b)
            assumes.append(dominance)
        moments = (None, None, None)
        if optimizer.second_moment_normalised(r.param, r.geometry):
            decay = _mono(rule.one_minus_beta2, f"{name}: 1 - beta2")
            half = decay if isinstance(decay, Undetermined) else decay / 2
            moments = (decay, _sum(gradient, half), _sum(_mono(rule.eps, f"{name}: eps"), half))
            assumes.insert(0, GAUSSIAN_GRADIENT_ENTRIES)
        out[name] = GroupExponents(_update(name, rule, r, optimizer, gradient), -B, *moments,
                                   tuple(dict.fromkeys(assumes)))
    return out


@dataclass(frozen=True)
class Base:
    """A parameter's values at the base sizes, supplied by the caller; the second-moment ones only where it has one."""
    update: float                   # lr |step| / weight RMS
    micro_batches: int
    one_minus_beta2: float | None = None
    gradient_rms: float | None = None
    eps: float | None = None


def onsets(e: GroupExponents, base: Base, sizes: Mapping[str, float], grid: Grid,
           level: float) -> dict[str, dict[str, float | Undetermined | None]]:
    """Per condition and axis, the size (others at base) where it is met; None where it does not move along the axis.
    The stored-add band (u/2, u] of `rise_band` (decay = gain = 1) sets ``stall``: the update ratio at u, below which
    RMS-size entries at a binade's foot stop moving (all by u/2), and ``quantise``: at 2u, below which they step a full
    spacing (up to 2x their lr; `update_bias`). ``accumulate``: 1/M at u, past which structured micro-batch increments
    are lost (all by M = 2/u; noise delays it, `accumulation_path`). ``freeze``: 1 - beta2 = u/2, below which normal v
    can no longer decrease. ``flush``: a fraction ``level`` of first v entries stays zero (v ~ g^2 is then also under
    `frozen_below`). ``eps``: eps equals the flush gradient; below it a flushed entry's step m / eps exceeds lr."""
    _, edge = rise_band(1, 1, grid.u, Execution.TWO_STEP)
    conditions = {"stall": (e.update, base.update, float(edge)),
                  "quantise": (e.update, base.update, float(2 * edge)),
                  "accumulate": (e.accumulate, 1 / base.micro_batches, float(edge))}
    if e.freeze is not None:
        if None in (base.one_minus_beta2, base.gradient_rms, base.eps):
            raise ValueError("a second-moment parameter needs base one_minus_beta2, gradient_rms and eps")
        flush = flush_gradient(base.one_minus_beta2, grid.tiny)
        conditions |= {"freeze": (e.freeze, base.one_minus_beta2, float(grid.u) / 2),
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
