"""Compounding rounding bias: a state stored in a low-precision format and updated in place by round-to-nearest-even
keeps the sign of its rounding error (Adam's moments, weights under steady steps, long sums). A format enters as a
`formats.Format` (its unit roundoff u and smallest subnormal), never by name; `exponents` and `onsets` carry each
effect's conditions along the engine's axes per parameter."""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from scipy import special

from .assumptions import (GAUSSIAN_GRADIENT_ENTRIES, GAUSSIAN_WEIGHTS, STRUCTURED_STEP, Choice, Stated,
                          upper_gradient)
from . import certified
from .calculus import MomentStatistic, Optimizer
from .errors import DerivationError
from .exponents import ONE, Mono, is_mono
from .formats import Format
from .grades import Formed, Grade
from .onset import gradient_rests
from .parameterization import Gauge, MultiplierFree, parameterize
from .sde import B, D, TrainingScale, Undetermined, parameter_schedules, sparse_batch_law
from .solve import Derivation


class Execution(Choice):
    """How a stored EMA x <- decay x + gain y is evaluated: each op rounded to the compute grid, the result to the
    storage grid (torch's CPU kernels compute in fp32; tests check their vectorised body bit for bit: a bf16 ``add_``
    rounds alpha y to bf16 first on its last numel mod 32 entries)."""
    TWO_STEP = "two-step"    # x.mul_(decay); x.add_ / addcmul_(gain y): Adam's v in torch's for-loop and foreach paths
    LERP = "lerp"            # x.lerp_(y, gain) = x + gain (y - x): Adam's m in torch's for-loop and foreach paths
    ONE_STEP = "one-step"    # decay x + gain y rounded once to storage (the compute grid is not applied)


def ema_step(x, y, decay, gain, store: Format, compute: Format, execution: Execution) -> Fraction:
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
    the spacing below x, which is >= u x / 2 (equal at a power of two, whose even significand keeps the tie). In any
    format a state below tiny / (2 (1 - decay)) = ``flush_gradient(1 - decay, tiny) ** 2`` cannot decrease either:
    (1 - decay) x stays under half the spacing, which is >= tiny / 2."""
    return 1 - Fraction(decay) <= u / 2


def rise_band(decay, gain, u: Fraction, execution: Execution) -> tuple[Fraction, Fraction] | tuple[float, float]:
    """(lo, hi]: a frozen normal state x rises iff y / x exceeds a threshold in (lo, hi] set by x's position in its
    binade (hi at a power of two). Two-step: gain y > spacing(x) / 2; otherwise gain y - (1 - decay) x > it. At gain 0
    no input moves the state: (inf, inf]."""
    if not freezes(decay, u):
        raise DerivationError(f"1 - decay = {1 - Fraction(decay)} exceeds u/2 = {u / 2}: the state is not frozen")
    leak = 0 if Execution(execution) is Execution.TWO_STEP else 1 - Fraction(decay)
    if gain == 0:
        return math.inf, math.inf
    return (leak + u / 2) / Fraction(gain), (leak + u) / Fraction(gain)


def constant_level(y, decay, gain, store: Format, compute: Format, execution: Execution,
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


def ratchet_drift(x: float, variance: float, gain: float, grid: Format) -> float:
    """E[round(x + gain g^2) - x] for g ~ N(0, variance): the expected rise per step of a frozen two-step state on the
    grid point x (GAUSSIAN_GRADIENT_ENTRIES). Each grid point above x is reached when x + gain g^2 passes the
    midpoint below it."""
    scale = gain * variance
    if scale == 0:
        return 0.0
    u, tiny = float(grid.unit_roundoff), float(grid.min_subnormal)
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


def ratchet_path(variances: Sequence[float], decay: float, gain: float, grid: Format) -> list[float]:
    """A frozen two-step state's path from zero under per-step gradient variances (MEAN_FIELD_RATCHET)."""
    if not freezes(decay, grid.unit_roundoff):
        raise DerivationError(f"1 - decay = {1 - decay} exceeds u/2 = {float(grid.unit_roundoff) / 2}: the state is "
                              "not frozen")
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


def update_bias(step: float, weight_rms: float, grid: Format, sd: float = 0.0, settled: bool = False) -> float:
    """Realised over intended mean change of weight entries ~ N(0, weight_rms^2) (GAUSSIAN_WEIGHTS) under one stored
    step N(step, sd^2): `rounded_mean` at each binade's spacing, weighted by the binade's mass (``settled``: a later
    step of a structured walk). Structured (sd = 0), a binade's factor is round(r) / r for r = |step| / spacing: 0
    below r = 1/2 (the entry stalls), up to 2 below 1, within 1 +- 1 / (2r) beyond (ties: `rounded_mean`). Entries
    within |step| of a binade's foot (a fraction ~ 2ur of them) cross into the finer binade below; they are not
    modelled. A zero step has no ratio (0 / 0): its limit is 0 where structured (every binade stalls below r = 1/2);
    with sd > 0 it is the slope of `rounded_mean` at zero, not derived."""
    if weight_rms == 0:
        raise DerivationError("update_bias: zero weight RMS (zero init): no binade mixture to weight")
    if step == 0:
        if sd > 0:
            raise DerivationError("update_bias: a zero stored step with noise has the undetermined ratio 0 / 0 (its "
                                  "limit, the slope of the rounded mean at zero, is not derived)")
        return 0.0
    top = math.ceil(math.log2(weight_rms)) + 7
    edges = 2.0 ** np.arange(top - 60, top + 1)
    mass = -np.diff(special.erfc(edges / (weight_rms * math.sqrt(2))))
    realised = [rounded_mean(step, sd, float(grid.ulp(edge)), settled) for edge in edges[:-1]]
    return float(mass @ realised) / step


def accumulation_path(mean: float, sd: float, count: int, grid: Format) -> list[float]:
    """A stored sum of ``count`` increments N(mean, sd^2) from zero (MEAN_FIELD_SUM; settled: zero is even). Its
    sd -> 0 limit stops where `constant_level` with decay = gain = 1 (the exact structured sum) does, to within a step:
    once the spacing passes 2 |mean|, after [1/u, 2/u) increments, without the sub-spacing offsets a crossing into a
    coarser binade leaves."""
    total, path = 0.0, []
    for _ in range(count):
        total += rounded_mean(mean, sd, float(grid.ulp(total)), settled=True)
        path.append(total)
    return path


def residual_deviation(margin: float) -> float:
    """The largest deviation from a quadratic's optimum, in spacings of its binade, that stored round-to-nearest GD at
    margin m = lr sharpness / 2 in (0, 1) does not reduce: a deviation of k spacings steps round(2mk) of them (the
    factor f = round(2mk) / (2mk) of `update_bias`), keeping a period-2 oscillation (m f >= 1) only if
    k <= 1 / (4 (1 - m)) (iff for an optimum on the grid, integer k; ties aside). Larger deviations contract: the bias
    leaves a loss floor of sharpness / 2 (bound spacing)^2, never a blow-up. Sharpness and margin are the caller's."""
    if not 0 < margin < 1:
        raise ValueError(f"margin {margin} outside (0, 1): GD on the quadratic is unstable in exact arithmetic")
    return 1 / (4 * min(margin, 1 - margin))


def flush_gradient(gain, tiny: Fraction) -> float:
    """|g| at or below which a zero state stays zero: gain g^2 <= tiny / 2 rounds to zero (ties to even); every g at
    gain 0."""
    if gain == 0:
        return math.inf
    return certified.product([(tiny / (2 * Fraction(gain)), Fraction(1, 2))])


def vanishes(eps, tiny: Fraction) -> bool:
    """Whether eps added to a zero denominator in the format of ``tiny`` rounds to zero (torch Adam's for-loop and
    foreach paths add it in the state's dtype; EngineOptimizer where each damped quantity is formed, `grades.Formed`)."""
    return Fraction(eps) <= tiny / 2


def _block(statistic: MomentStatistic | None) -> tuple[int, int]:
    """The one-square law's counts; block reductions round their squares and reduction before the EMA gain."""
    if statistic is not None and (statistic.mean or statistic.counts != (1, 1)):
        raise DerivationError("intermediate-rounding: the executed block flush law is not derived")
    return 1, 1


def flushed_fraction(gradient_rms: float, gain, tiny: Fraction, statistic: MomentStatistic | None = None) -> float:
    """The fraction of entries whose first v stays zero (GAUSSIAN_GRADIENT_ENTRIES), for a fused one-square update.
    Blocks and eps inside v are refused: the single-round undamped chi-square law does not model their execution.
    A zero gradient RMS (every entry zero) flushes all of them."""
    read, over = _block(statistic)
    if statistic is not None and statistic.damped:
        raise DerivationError("damped-statistic: eps inside v is a separately rounded term; its flush fraction is not "
                              "derived")
    if gradient_rms == 0:
        return 1.0
    return float(special.gammainc(read / 2, over * (flush_gradient(gain, tiny) / gradient_rms) ** 2 / 2))   # chi2 CDF


def entry_root_law(transform) -> str | None:
    """Why a flushed entry's step is not m / eps (None: it is), the law the flush and eps conditions of `onsets` read:
    its one damped quantity must be each entry's root stored second moment (grade (0, 1), `entrywise`), formed with
    its eps in the state's dtype (`grades.Formed`), so a zero stored entry leaves m / eps."""
    quantities = transform.damped_quantities or ()
    if len(quantities) != 1:
        return f"its eps damps {len(quantities)} quantities"
    ((quantity, formed),) = quantities
    if formed is not Formed.STATE:
        return f"its eps is added {formed.value}, not in the store format"
    if not transform.entrywise or quantity.grades != {Grade(second=1)}:
        return f"its eps is added to {quantity} (grade {quantity.spread}), not each entry's root second moment"
    return None


@dataclass(frozen=True)
class GroupExponents:
    """A parameter's exponents of the quantities `onsets` compares with a threshold (None: no running second moment)."""
    update: Mono | Undetermined     # one stored step entry over the stored weight RMS: lr |step| / |w|
    accumulate: Mono                # one micro-batch's share of the step, 1 / M = b / B at a fixed micro-batch b
    freeze: Mono | Undetermined | None     # 1 - beta2
    flush: Mono | Undetermined | None      # one step's stored gradient RMS over the flush gradient: g (1 - beta2)^(1/2)
    eps: Mono | Undetermined | None        # eps's root (inside v: eps^(1/2)) over the flush gradient
    statistic: MomentStatistic | None = None    # v's, where its flush law is derived: its block's and eps's place
    assumes: tuple[Stated, ...] = ()

    @property
    def eps_in_v(self) -> bool:
        """eps enters v as its own term (`MomentStatistic.damped`), not its root."""
        return self.statistic is not None and self.statistic.damped


def _exponent(scale, what: str) -> Mono | Undetermined:
    if scale is None:
        return Undetermined(f"{what}: none derived")
    if is_mono(scale) or isinstance(scale, Undetermined):
        return scale
    return Undetermined(f"{what} is piecewise ({scale})")


def _sum(*parts: Mono | Undetermined) -> Mono | Undetermined:
    return next((p for p in parts if isinstance(p, Undetermined)), None) or sum(parts, Mono())


def _update(name: str, rule, r, optimizer: Optimizer, gradient: Mono | Undetermined,
            gain: Mono | Undetermined) -> Mono | Undetermined:
    """lr times the transform's entry at the stored gradient, its first moment times the executed filter's ``gain``
    (heavy ball's partial sum, `sde.ScheduleExponents.gain`), over the stored init RMS."""
    if rule.init_std is None:
        return Undetermined(f"{name}: zero init; a structured walk from zero stalls after [1/u, 2/u) steps "
                            "(`constant_level` with decay = gain = 1)")
    if optimizer.manifold_for(r.param, r.geometry) is not None:
        return Undetermined(f"{name}: a manifold step; its retraction's rounding is not modelled")
    if isinstance(gradient, Undetermined):
        return gradient
    transform = optimizer.transform_for(r.param, r.geometry)
    entry = transform.entry(gradient, r.geometry.read_fan_in, r.param.fan_out)
    if not transform.output.homogeneous:
        return Undetermined(f"{name}: its step is {transform.output.spread}")
    carried = gain if isinstance(gain, Undetermined) else gain * transform.output.grade.first
    weight = _exponent(rule.init_std, f"{name}: init")
    return _sum(_exponent(rule.lr, f"{name}: lr"), entry, carried,
                weight if isinstance(weight, Undetermined) else -weight)


def _flush_and_eps(name: str, statistics, gradient: Mono | Undetermined, eps: Mono | Undetermined,
                   half: Mono | Undetermined
                   ) -> tuple[Mono | Undetermined, Mono | Undetermined, MomentStatistic | None]:
    """The flush and eps exponents of a parameter's v (`GroupExponents`), from where its damping sits, and the statistic
    whose flush law `onsets` reads: one square (`flushed_fraction`), with eps
    inside it where the executor adds it as its own term. eps on the root has g's units; eps
    inside v g^2's, so its root is compared with the flush gradient."""
    refused = None
    if len(statistics) > 1:
        what = ", ".join(f"{s.label} of {s.terms} squares" for s in statistics)
        refused = f"its v keeps several statistics ({what}); one statistic's flush law does not apply"
    elif statistics[0].read != ONE or statistics[0].terms != ONE:
        refused = (f"its v adds a growing number of squares ({statistics[0].read} read of {statistics[0].terms}); the "
                   "flush law of a growing block is not derived")
    elif statistics[0].counts is None:
        refused = "its v's block size at the base is unknown (declare the base sizes)"
    elif statistics[0].damped and statistics[0].counts != (1, 1):
        refused = "eps enters each square of its v's block, so v flushes where their sum does; that law is not derived"
    elif statistics[0].mean or statistics[0].counts != (1, 1):
        refused = ("intermediate-rounding: its block squares and reduction round before the EMA gain; "
                   "the flush law is not derived")
    if refused is not None:
        return (Undetermined(f"{name}: {refused}"),) * 2 + (None,)
    (statistic,) = statistics
    root = eps / 2 if statistic.damped and not isinstance(eps, Undetermined) else eps
    return _sum(gradient, half), _sum(root, half), statistic


def exponents(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
              training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> dict[str, GroupExponents]:
    """Per trainable parameter, from `parameterize`. One step's stored gradient is the effective gradient times the
    gauge's multiplier, times the minibatch mean's root second moment when ``training`` is given (without it no
    exponent carries batch or tokens but ``accumulate``). Each rests on its rule's premises and, where the gradient
    order it reads rests on the training-built alignment, on that too (`onset.gradient_rests`). A refused rule's
    (`Rule.refused`) exponents are undetermined, naming the refusal."""
    rules = parameterize(d, optimizer, gauge, training)
    schedules = {} if training is None else parameter_schedules(d, optimizer, training)
    rests = gradient_rests(d, optimizer)
    out = {}
    for name, rule in rules.items():
        if rule.lr is None:
            continue
        r = d.params[name]
        if rule.refused:            # no exponent read off a refused rule's coefficients
            refused = Undetermined(f"{name}: its coefficients are not derived: {rule.refused[0]}")
            out[name] = GroupExponents(refused, -B, refused, refused, refused, None, tuple(rule.assumes))
            continue
        # each onset compares a lower bound on its quantity with a threshold: one rising with the gradient (the flush
        # gradient, a rising step) reads the gradient's lower end (none: undetermined), one falling its upper end
        multiplier = _exponent(rule.multiplier, f"{name}: multiplier")
        gradient = _sum(r.reading.gradient, multiplier)
        low = (Undetermined(f"{name}: its gradient is only bounded above, with no lower end "
                            f"({upper_gradient(r.reading.causes)}): an onset its lower end sets is not derived")
               if r.reading.lo is None and r.reading.gradient is not None else _sum(r.reading.lo, multiplier))
        aligned = (rests.stated,) if name in rests.params else ()
        assumes = [GAUSSIAN_WEIGHTS, STRUCTURED_STEP, *rule.assumes, *aligned]
        gain = schedules[name].gain if name in schedules else Mono()
        if training is not None:
            scale = training[name] if isinstance(training, Mapping) else training
            exposure = rule.exposure.scale
            _, b, dominance, error = scale.moments(batch=B + exposure, tokens=D + exposure, require_first=False)
            batch = Undetermined(error) if error else sparse_batch_law(name, r.geometry) or b
            gradient, low = _sum(gradient, batch), _sum(low, batch)
            assumes.append(dominance)
        moments = (None, None, None, None)
        statistics = optimizer.second_moment_statistics_for(r.param, r.geometry)
        why = entry_root_law(optimizer.transform_for(r.param, r.geometry))
        if isinstance(statistics, str):
            reasons = f"{statistics}; its v's scale and clock are not derived" + (f"; {why}" if why else "")
            moments = (Undetermined(f"{name}: {reasons}"),) * 3 + (None,)
        elif statistics:
            # freezing reads 1 - beta2 alone, as Adam's
            decay = _exponent(rule.one_minus_beta2, f"{name}: 1 - beta2")
            half = decay if isinstance(decay, Undetermined) else decay / 2
            moments = (decay, *_flush_and_eps(name, statistics, low, _exponent(rule.eps, f"{name}: eps"), half))
            if moments[3] is not None and not moments[3].damped and why is not None:
                # eps on the root: the onsets read a flushed entry's step as m / eps (`entry_root_law`)
                moments = (decay, *(Undetermined(f"{name}: {why}"),) * 2, None)
            assumes.insert(0, GAUSSIAN_GRADIENT_ENTRIES)
        rising = optimizer.noise_powers(r.param, r.geometry)[0] > 0      # the step's entry grows with the gradient
        out[name] = GroupExponents(_update(name, rule, r, optimizer, low if rising else gradient, gain), -B, *moments,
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


def onsets(e: GroupExponents, base: Base, sizes: Mapping[str, float], grid: Format,
           level: float) -> dict[str, dict[str, float | Undetermined | None]]:
    """Per condition and axis, the size (others at base) where it is met; None where it does not move along the axis.
    The stored-add band (u/2, u] of `rise_band` (decay = gain = 1) sets ``stall``: the update ratio at u, below which
    RMS-size entries at a binade's foot stop moving (all by u/2), and ``quantise``: at 2u, below which they step a full
    spacing (up to 2x their lr; `update_bias`). ``accumulate``: 1/M at u, past which structured micro-batch increments
    are lost (all by M = 2/u; noise delays it, `accumulation_path`). ``freeze``: 1 - beta2 = u/2, below which normal v
    can no longer decrease. ``eps``: eps's root equals the flush gradient; below it a flushed entry's step m / eps
    exceeds lr (eps on sqrt(v)), or eps no longer keeps a zero gradient's v above zero (eps inside v, `eps_in_v`).
    ``flush``: a fraction ``level`` of first v entries (on its support) stays zero under v's block law
    (`flushed_fraction`; v ~ g^2 is then also under `freezes`); with eps inside v, only once eps flushes too (the
    executor adds it as its own rounded term). Every condition holds below its threshold; one of several (flush with
    eps inside v) holds where all do: from the most restrictive onset, or only between two sizes (undetermined: no one
    onset)."""
    if base.micro_batches < 1:
        raise DerivationError(f"onsets: {base.micro_batches} micro-batches: 1 / M has no value (at least one is read)")
    _, edge = rise_band(1, 1, grid.unit_roundoff, Execution.TWO_STEP)
    conditions = {"stall": ((e.update, _square(base.update), _square(edge)),),
                  "quantise": ((e.update, _square(base.update), _square(2 * edge)),),
                  "accumulate": ((e.accumulate, Fraction(1, base.micro_batches) ** 2, _square(edge)),)}
    if e.freeze is not None:
        if not 0 < level < 1:
            raise DerivationError(f"onsets: flush level {level} outside (0, 1): a fraction 0 flushes only at "
                                  "unbounded gradients, 1 only at zero gradient, so no gradient RMS sets it")
        if None in (base.one_minus_beta2, base.gradient_rms, base.eps):
            raise ValueError("a second-moment parameter needs base one_minus_beta2, gradient_rms and eps")
        over = 2 * Fraction(base.one_minus_beta2) / grid.min_subnormal      # 1 / the flush gradient squared
        eps = (e.eps, (Fraction(base.eps) if e.eps_in_v else _square(base.eps)) * over, Fraction(1))
        gradient = (e.flush, _square(base.gradient_rms) * over, _flush_level(e.statistic, level))
        conditions |= {"freeze": ((e.freeze, _square(base.one_minus_beta2), _square(grid.unit_roundoff / 2)),),
                       "flush": (gradient, eps) if e.eps_in_v else (gradient,),
                       "eps": (eps,)}
    return {name: {axis: _onset(atoms, axis, size) for axis, size in sizes.items()}
            for name, atoms in conditions.items()}


def _square(x) -> Fraction:
    return Fraction(x) ** 2


def _flush_level(statistic: MomentStatistic | None, level: float) -> Fraction | None:
    """The square of the gradient RMS over the flush gradient at which a fraction ``level`` of first v entries stays
    zero (the inverse of `flushed_fraction`), bounded above within a relative 2^-64 by a certified lower bound on the
    chi-square quantile: the larger end, so the onsets' flush region contains the true one."""
    if statistic is None:       # the flush exponent is then undetermined, which `_onset` returns without this value
        return None
    read, over = _block(statistic)
    return Fraction(over) / (2 * _quantile_below(Fraction(read, 2), level))


def _quantile_below(shape: Fraction, level: float) -> Fraction:
    """A dyadic x below the x* with P(shape, x*) = ``level``, within a relative 2^-64: its binade by halving or
    doubling from 1, then bisection, each comparison of P with ``level`` certified (`certified.sign`: a tie at a dyadic
    point is refused as undecided)."""
    def above(x: Fraction) -> bool:
        return certified.sign(lambda a: a.sub(_regularized_gamma(shape, x, a), a.value(Fraction(level)))) > 0
    low = Fraction(1)
    while above(low):
        low /= 2
    while not above(2 * low):
        low *= 2
    high = 2 * low
    for _ in range(64):
        middle = (low + high) / 2
        low, high = (low, middle) if above(middle) else (middle, high)
    return low


def _regularized_gamma(shape: Fraction, x: Fraction, a: certified.Arithmetic) -> certified.Interval:
    """P(shape, x) = x^shape e^-x sum_n x^n / (shape (shape + 1) ... (shape + n)) / Gamma(shape), the positive series
    summed until its term ratio is at most 1/2 (so the tail is at most the last term) and the last term is below
    10^-digits of the sum; Gamma(1/2) = sqrt(pi), other shapes refused (no certified Gamma here)."""
    if shape != Fraction(1, 2):
        raise ValueError(f"the flush quantile is certified for one square (shape 1/2) only, not shape {shape}")
    term = total = a.value(1 / shape)
    n, ratio = 0, x / (shape + 1)
    while ratio > Fraction(1, 2) or term[1] > a.near.scaleb(total[0], -a.digits):
        n += 1
        ratio = x / (shape + n)
        term = a.mul(term, a.value(ratio))
        total = a.add(total, term)
    total = total[0], a.up.add(total[1], term[1])
    head = a.exp(a.sub(a.mul(a.value(shape), a.ln(x)), a.value(x)))
    return a.div(a.mul(head, total), a.sqrt(a.pi))


def _onset(atoms, axis: str, size: float) -> float | Undetermined | None:
    """Where every (exponent, base value^2, threshold^2) of ``atoms`` holds (value below threshold) along ``axis``,
    from ``size`` at the base, decided on the exact squares, each onset rounded into where it fails
    (`certified.bound`: a float size compares with it exactly); None where that does not move along it."""
    above, below = [], []      # holds from each onset up (a falling value), or up to it
    for exponent, value, threshold in atoms:
        if isinstance(exponent, Undetermined):
            return exponent
        power = exponent.get(axis)     # 0 for an axis the monomial lacks
        if power == 0:
            if value > threshold:      # never holds along the axis
                return None
            continue
        if value == 0:                 # zero at the base, so at every size
            continue
        terms = [(Fraction(size), Fraction(1)), (Fraction(threshold) / Fraction(value), 1 / (2 * power))]
        (below if power > 0 else above).append(certified.bound(terms, power < 0))     # rounded into where it fails
    if above and below:
        return Undetermined(f"holds along {axis} only from {max(above):g} to {min(below):g} (none if reversed)")
    return max(above) if above else min(below) if below else None
