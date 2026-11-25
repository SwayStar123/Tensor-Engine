"""Update stagnation: a weight stored in format F keeps its value when a step is below half its grid spacing.

`stays` is the exact per-entry condition: an entry surely stalls when |d| < u|w|/2, and since ulp(w)/|w| lies in
(u, 2u] for normal w, a normal entry surely moves when |d| > u|w| (`ROUND_NEAREST_STALL`; at |d| = u|w| a power of
two keeps its even significand).
`unchanged_fraction` sums `stays` over the format grid for Gaussian weights; `guaranteed_fraction` is the sure-stall
part. `ratio` is the gauge-invariant exponent of the stored step RMS over the stored weight RMS; `stagnation` reports
where a caller-chosen stalled fraction is reached, at caller-supplied base values and step law only.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from ..assumptions import GAUSSIAN_ENTRIES, Choice, Stated, Unverifiable
from ..calculus import Optimizer
from ..claims import ROUND_NEAREST_STALL
from ..exponents import is_mono
from ..formats import FP32, Format
from ..sde import TrainingScale, Undetermined, parameter_schedules
from ..solve import Derivation
from .quantity import Quantity, scheduled, weight_scale

INDEPENDENT_STEP = Stated("step independent of the weight",
                          "Step entries are symmetric, independent of the weight entry (no decay term), follow the "
                          "stated law, and put no atom on a half or quarter grid spacing.",
                          unverifiable=Unverifiable.IDEALISED)
DOMINANT_PART = Stated("dominant weight part",
                       "The stored weight RMS scales as the larger of its init and grown parts; for a zero-init group "
                       "the base weight RMS is that of its accumulated updates.", unverifiable=Unverifiable.LIMIT)
BASE_PHASE = Stated("weight binade phase at base",
                    "The stalled-fraction crossing holds the weight's position within its binade at the base RMS; "
                    "the exact fraction moves with log2 of the weight scale (a staircase for a constant-magnitude "
                    "law). The base build's own phase is the one the fraction is computed at; what is held is the "
                    "phase at the other sizes the crossing extrapolates to, which no base-build read fixes.",
                    unverifiable=Unverifiable.IDEALISED)
STEP_SCALE = Stated("stationary step RMS", "The base step RMS is the stationary one at peak lr (not a first step: "
                    "Adam's is sign-like, RMS lr).", unverifiable=Unverifiable.TRAINING)
KAHAN_BOUND = Stated("Kahan stall bound",
                     "An entry surely stalls when |d| < u^2|w|/4: a carry needs the compensation c at half the spacing "
                     "h >= u|w| toward the step, and c stops growing once |d| < ulp(c)/2 = u h/4. A c subnormal where "
                     "it must carry (h/4 < min_normal) stalls below min_subnormal/2 instead.",
                     unverifiable=Unverifiable.IDEALISED)


class StepLaw(Choice):
    """The law of |step| / RMS(step), a caller input (it depends on the optimizer's state, not only its transform)."""
    CONSTANT = "constant"     # sign-like steps (sign descent, Adam's first step): |d| equals its RMS
    GAUSSIAN = "gaussian"

    def cdf(self, x: float) -> float:
        """P(|d| / RMS < x)."""
        return float(1 < x) if self is StepLaw.CONSTANT else math.erf(x / math.sqrt(2))

    def below(self, c: float) -> float:
        """P(|d| < c |w|) for Gaussian w and d of RMS one weight RMS (scale c by 1 / ratio)."""
        return math.erfc(1 / (c * math.sqrt(2))) if self is StepLaw.CONSTANT else 2 / math.pi * math.atan(c)


def stays(fmt: Format, w, delta) -> bool:
    """Whether round-to-nearest-even in ``fmt`` maps the representable ``w`` plus ``delta`` back to ``w``."""
    w, delta = Fraction(w), Fraction(delta)
    if w < 0:
        w, delta = -w, -delta
    up = fmt.ulp(w)
    if (w / up).denominator != 1 or w > fmt.max:
        raise ValueError(f"{w} is not representable in {fmt.name}")
    down = fmt.ulp(w - fmt.min_subnormal)    # the spacing below w: halved when w is a power of two above min_normal
    if -down / 2 < delta < up / 2:
        return True
    return delta in (up / 2, -down / 2) and (w / up).numerator % 2 == 0


def unchanged_fraction(fmt: Format, weight_rms: float, abs_step_cdf: Callable[[float], float]) -> float:
    """P(an entry stays) under GAUSSIAN_ENTRIES and INDEPENDENT_STEP; ``abs_step_cdf(x)`` = P(|step| < x)."""
    def mass(lo: float, hi: float) -> float:
        return math.erf(hi / (weight_rms * math.sqrt(2))) - math.erf(lo / (weight_rms * math.sqrt(2)))

    tiny, normal = float(fmt.min_subnormal), float(fmt.min_normal)
    total = mass(0.0, normal - tiny / 2) * abs_step_cdf(tiny / 2)
    for e in range(round(math.log2(normal)), math.floor(math.log2(fmt.max)) + 1):
        edge = 2.0 ** e
        h = float(fmt.ulp(Fraction(2) ** e))
        start = edge - (h / 2 if edge > normal else h) / 2
        total += mass(start, 2 * edge - h / 2) * abs_step_cdf(h / 2)
        if edge > normal:      # the power of two itself moves down at a quarter spacing
            total -= mass(start, edge + h / 2) * (abs_step_cdf(h / 2) - abs_step_cdf(h / 4)) / 2
    return total


def guaranteed_fraction(bound: float, step_ratio: float, law: StepLaw) -> float:
    """The fraction of entries with |step| < bound |w|, which surely stall when ``bound`` is a sure-stall bound."""
    return law.below(bound / step_ratio)


def _largest_ratio(fraction: Callable[[float], float], level: float) -> float:
    """The largest step / weight ratio at which the nonincreasing ``fraction`` still reaches ``level``."""
    if not 0 < level < 1:
        raise ValueError(f"stalled fraction level must lie in (0, 1), got {level}")
    lo, hi = 1e-30, 1.0
    if fraction(lo) < level:
        raise ValueError(f"stalled fraction level {level} is not reached: the fraction is {fraction(lo)} at ratio {lo}")
    while fraction(hi) >= level:
        hi *= 2
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if fraction(mid) >= level else (lo, mid)
    return lo


def stall_ratio(fmt: Format, weight_rms: float, law: StepLaw, level: float) -> float:
    """The largest step / weight RMS ratio at which at least ``level`` of the entries stall (BASE_PHASE)."""
    return _largest_ratio(lambda r: unchanged_fraction(fmt, weight_rms, lambda x: law.cdf(x / (r * weight_rms))),
                          level)


def ratio(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale] | None = None
          ) -> dict[str, tuple[Quantity | Undetermined, tuple[Stated, ...]]]:
    """The stored step / weight RMS ratio per trainable parameter (no base value), with the schedule's assumptions. The
    multiplier cancels, so it holds in every gauge; a piecewise ratio is an envelope (no single crossing). Without
    ``training`` it has no batch or tokens part."""
    schedules = {} if training is None else parameter_schedules(d, optimizer, training)
    result = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        weight = weight_scale(d, name)
        if isinstance(weight, Undetermined):
            result[name] = (weight, ())
            continue
        step = r.mu - weight
        if name in schedules:
            s = schedules[name]
            result[name] = (scheduled(step, s.update, s.axes), s.assumes)
        else:
            result[name] = (Quantity(step), ())
    return result


@dataclass(frozen=True)
class Fix:
    name: str
    bound: Fraction | None    # |step| / |w| below which an entry surely still stalls; None: none in expectation
    condition: str


def fixes(fmt: Format) -> tuple[Fix, ...]:
    u, stall = fmt.unit_roundoff, ROUND_NEAREST_STALL.value("stall")
    return (
        Fix("fp32 master weights", stall * FP32.unit_roundoff,
            "the step is applied to an fp32 copy and the format holds only a cast of it"),
        # the sure-stall bound of c at the power of two h/2, h > u|w| the spacing at w
        Fix("Kahan-compensated update", stall * u * (u / 2),
            "KAHAN_BOUND; c is normal where it carries for |w| >= 4 min_normal / u = "
            f"{float(4 * fmt.min_normal / u):.3g}"),
        Fix("stochastic rounding", None,
            "E[SR(w + d)] = w + d, so no step stalls in expectation; each adds per-entry variance <= u^2 |w + d|^2 "
            "(STOCHASTIC_ROUNDING_VARIANCE)"),
    )


@dataclass(frozen=True)
class Stagnation:
    param: str
    format: Format
    level: float                          # the stalled fraction the crossings are solved for
    ratio: Quantity | Undetermined        # stationary stored step / weight RMS at peak lr; base None: not supplied
    crossings: dict[str, float | None]    # axis -> size where `level` of the entries stall (BASE_PHASE)
    guaranteed: dict[str, float | None]   # axis -> size where `level` of the entries surely stall (|d| < u|w|/2)
    fix_crossings: dict[str, dict[str, float | None]]    # fix name -> axis -> the same for its sure-stall bound
    why: tuple[str, ...]                  # why a crossing is None
    assumes: tuple[Stated, ...]


def stagnation(d: Derivation, optimizer: Optimizer, fmt: Format, law: StepLaw, level: float,
               base: Mapping[str, tuple[float, float]], base_sizes: Mapping[str, float],
               training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> list[Stagnation]:
    """One record per trainable parameter. ``base``: name -> (stored weight RMS, stationary stored step RMS at peak lr)
    at ``base_sizes``; a parameter missing from it gets no crossings."""
    records = []
    for name, (quantity, scheduled_assumes) in ratio(d, optimizer, training).items():
        weight_step = base.get(name)
        if weight_step and min(weight_step) <= 0:
            raise ValueError(f"{name}: base weight and step RMS must be positive, got {weight_step}")
        why = [] if weight_step else ["no base weight and step RMS supplied"]
        if training is None:
            why.append("batch and tokens: no training scale given")
        if isinstance(quantity, Undetermined):
            why.append(quantity.reason)
            records.append(Stagnation(name, fmt, level, quantity, {}, {}, {}, tuple(why), ()))
            continue
        if quantity.open:
            why.append(f"{', '.join(sorted(quantity.open.axes))}: {quantity.open.why.reason}")
        if not is_mono(quantity.exponent):
            why.append(f"the ratio is piecewise ({quantity.exponent}): no single crossing")
        quantity = replace(quantity, base=None if weight_step is None else weight_step[1] / weight_step[0])
        axes = sorted(quantity.exponent.axes | set(base_sizes))
        why += [f"{axis}: no base size" for axis in axes if axis not in base_sizes]

        def crossings(limit: Callable[[], float]) -> dict[str, float | None]:
            if quantity.base is None:
                return dict.fromkeys(axes)
            level_ratio = limit()
            return {axis: None if axis not in base_sizes else quantity.crossing(level_ratio, axis, base_sizes[axis])
                    for axis in axes}

        def sure(bound: Fraction) -> Callable[[], float]:
            return lambda: _largest_ratio(lambda r: guaranteed_fraction(float(bound), r, law), level)

        assumes = (GAUSSIAN_ENTRIES, INDEPENDENT_STEP, DOMINANT_PART, BASE_PHASE, KAHAN_BOUND)
        records.append(Stagnation(
            name, fmt, level, quantity, crossings(lambda: stall_ratio(fmt, weight_step[0], law, level)),
            crossings(sure(ROUND_NEAREST_STALL.value("stall") * fmt.unit_roundoff)),
            {fix.name: crossings(sure(fix.bound)) for fix in fixes(fmt) if fix.bound is not None}, tuple(why),
            assumes + ((STEP_SCALE, *scheduled_assumes) if training is not None else ())))
    return records


def schedule_tail(fmt: Format, weight_rms: float, peak_ratio: float, law: StepLaw, level: float,
                  shape: Callable[[float], float], points: int = 100_000) -> float:
    """The final fraction T of the run in which at least ``level`` of the entries stall: shape(tau) * peak_ratio <=
    `stall_ratio` on all of (1 - T, 1], for a schedule shape on [0, 1] equal to 1 at peak. Scanned on ``points`` cells,
    the boundary bisected (shape continuous there); a stretch that rises back inside one cell is not seen."""
    limit = stall_ratio(fmt, weight_rms, law, level)

    def stalls(tau: float) -> bool:
        return shape(tau) * peak_ratio <= limit

    if not stalls(1.0):
        return 0.0
    k = next((k for k in range(points - 1, -1, -1) if not stalls(k / points)), None)
    if k is None:
        return 1.0
    lo, hi = k / points, (k + 1) / points
    while hi - lo > 1e-12:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if stalls(mid) else (mid, hi)
    return 1.0 - hi
