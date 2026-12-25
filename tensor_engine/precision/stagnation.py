"""Update stagnation: a weight stored in format F keeps its value when a step is below half its grid spacing.

`stays` is the exact per-entry condition: an entry surely stalls when |d| < u|w|/2, and since ulp(w)/|w| lies in
(u, 2u] for normal w, a normal entry surely moves when |d| > u|w| (`ROUND_NEAREST_STALL`; at |d| = u|w| a power of
two keeps its even significand).
`unchanged_fraction` sums the strict half-spacing diagnostic for Gaussian weights (float erf / erfc masses);
`guaranteed_fraction` is the sure-stall part. `ratio` is the gauge-invariant exponent of the stored step RMS over the
stored weight RMS; `stagnation` reports where a caller-chosen stalled fraction is reached, at caller-supplied base
values and step law only.
"""
from __future__ import annotations

import functools
import math
import struct
import sys
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from ..assumptions import GAUSSIAN_ENTRIES, Choice, Stated
from ..calculus import Optimizer
from ..certified import Arithmetic
from ..claims import ROUND_NEAREST_STALL
from ..errors import DerivationError
from ..exponents import is_mono
from ..formats import FP32, Format, floor_log2
from ..intervals import PREC, I, divide
from ..sde import TrainingScale, Undetermined, parameter_schedules
from ..solve import Derivation
from .quantity import Quantity, per_weight, scheduled, weight_scale

INDEPENDENT_STEP = Stated("step independent of the weight",
                          "Step entries are symmetric, independent of the weight entry (no decay term), follow the "
                          "stated law, and put no atom on a half or quarter grid spacing.")
DOMINANT_PART = Stated("dominant weight part",
                       "The stored weight RMS scales as the larger of its init and grown parts; for a zero-init group "
                       "the base weight RMS is that of its accumulated updates.")
BASE_PHASE = Stated("weight binade phase at base",
                    "The stalled-fraction crossing holds the weight's position within its binade at the base RMS; "
                    "the exact fraction moves with log2 of the weight scale (a staircase for a constant-magnitude "
                    "law).")
STEP_SCALE = Stated("stationary step RMS", "The base step RMS is the stationary one at peak lr (not a first step: "
                    "Adam's is sign-like, RMS lr).")
KAHAN_BOUND = Stated("Kahan stall bound",
                     "An entry surely stalls when |d| < u^2|w|/4: a carry needs the compensation c at half the spacing "
                     "h >= u|w| toward the step, and c stops growing once |d| < ulp(c)/2 = u h/4. A c subnormal where "
                     "it must carry (h/4 < min_normal) stalls below min_subnormal/2 instead.")


_LARGEST = Fraction(sys.float_info.max)


def _float(x: Fraction) -> float:
    """``x`` to the nearest float, inf past the largest."""
    return float(x) if x <= _LARGEST else math.inf


class StepLaw(Choice):
    """The law of |step| / RMS(step), a caller input (it depends on the optimizer's state, not only its transform)."""
    CONSTANT = "constant"     # sign-like steps (sign descent, Adam's first step): |d| equals its RMS
    GAUSSIAN = "gaussian"

    def cdf(self, x: float | Fraction) -> float:
        """P(|d| / RMS < x): the constant law's step compared exactly, the Gaussian's erf in float."""
        return float(1 < x) if self is StepLaw.CONSTANT else math.erf(_float(Fraction(x)) / math.sqrt(2))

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


@functools.lru_cache(maxsize=256)
def _cells(fmt: Format, weight_rms: float) -> tuple[tuple[float, tuple[Fraction, ...]], ...]:
    """Per stretch of the format grid: its Gaussian weight mass, and the half spacings whose |step| CDFs average to
    the stretch's stay probability (a power of two moves down at a quarter spacing)."""
    def mass(lo: Fraction, hi: Fraction) -> float:      # erfc in the tail keeps mass erf's saturation would lose
        lo, hi = (_float(x / Fraction(weight_rms)) / math.sqrt(2) for x in (lo, hi))
        return math.erf(hi) - math.erf(lo) if lo < 1 else math.erfc(lo) - math.erfc(hi)

    tiny, normal = fmt.min_subnormal, fmt.min_normal
    cells = [(mass(Fraction(0), normal - tiny / 2), (tiny / 2,))]
    for e in range(floor_log2(normal), fmt.emax + 1):
        edge = Fraction(2) ** e
        h = fmt.ulp(edge)
        start = edge - (h / 2 if edge > normal else h) / 2
        end = min(2 * edge - h / 2, fmt.overflow)       # the top binade stops where rounding overflows
        if edge > normal:
            boundary = min(edge + h / 2, end)
            cells.append((mass(start, boundary), (h / 2, h / 4)))
            start = boundary
        cells.append((mass(start, end), (h / 2,)))
    return tuple(cells)


def unchanged_fraction(fmt: Format, weight_rms: float, abs_step_cdf: Callable[[Fraction], float]) -> float:
    """Stalled fraction with no spacing ties, using ``abs_step_cdf(x)`` = P(|step| < x) and Gaussian weight masses."""
    if not math.isfinite(weight_rms) or weight_rms <= 0:
        raise ValueError("weight RMS must be positive and finite")
    return math.fsum(m * sum(map(abs_step_cdf, halves)) / len(halves) for m, halves in _cells(fmt, weight_rms))


def guaranteed_fraction(bound: float, step_ratio: float, law: StepLaw) -> float:
    """The fraction of entries with |step| < bound |w|, which surely stall when ``bound`` is a sure-stall bound."""
    return law.below(bound / step_ratio)


def _largest_ratio(fraction: Callable[[float], float], level: float) -> float:
    """The greatest finite binary64 ratio at which the nonincreasing ``fraction`` reaches ``level``."""
    if not 0 < level < 1:
        raise ValueError(f"stalled fraction level must lie in (0, 1), got {level}")

    def value(bits):
        return struct.unpack(">d", struct.pack(">Q", bits))[0]

    # Positive IEEE encodings are ordered; the invariant brackets every representable threshold, including jumps.
    lo, hi = 0, 0x7ff0000000000000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if fraction(value(mid)) >= level else (lo, mid)
    if lo == 0:
        tiny = math.ulp(0.0)
        raise ValueError(f"stalled fraction level {level} is not reached: the fraction is {fraction(tiny)} at ratio "
                         f"{tiny}")
    return value(lo)


def stall_ratio(fmt: Format, weight_rms: float, law: StepLaw, level: float) -> float:
    """The largest binary64 step / weight RMS ratio reaching ``level`` under the strict, no-ties diagnostic."""
    def fraction(r):
        scale = Fraction(weight_rms) * Fraction(r)
        return unchanged_fraction(fmt, weight_rms, lambda x: law.cdf(Fraction(x) / scale))
    return _largest_ratio(fraction, level)


def _constant_cutoff(fmt: Format, weight_rms: float, level: float) -> Fraction:
    """The half-spacing at which the strict diagnostic flips; RNE at equality is not decided here."""
    if not 0 < level < 1:
        raise ValueError(f"stalled fraction level must lie in (0, 1), got {level}")
    at_zero = unchanged_fraction(fmt, weight_rms, lambda x: float(x > 0))
    cells = _cells(fmt, weight_rms)
    # Budget one ulp per weighted mass and two for fsum, relative to the computed libm masses.
    error = sum(Fraction(math.ulp(m)) for m, _ in cells)

    def below(step: Fraction) -> bool:
        fraction = at_zero if step == 0 else unchanged_fraction(fmt, weight_rms, lambda half: float(half > step))
        if abs(Fraction(fraction) - Fraction(level)) <= error + 2 * Fraction(math.ulp(fraction)):
            raise DerivationError("the stalled fraction level is within the constant-law mass rounding bound")
        return fraction < level

    if below(Fraction(0)):
        raise ValueError(f"stalled fraction level {level} is not reached for this weight law")
    points = sorted({x for _, halves in cells for x in halves})
    return points[bisect_left(points, True, key=below)] / Fraction(weight_rms)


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
            result[name] = (scheduled(step, per_weight(s.update, s.trained), s.axes), s.assumes)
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


class Arc(Choice):
    """The shape of a monotone schedule arc between its endpoint values; an inverse-sqrt or exponential arc is no
    declared shape (no shipped schedule kind) and is refused."""
    LINEAR = "linear"
    COSINE = "cosine"       # a half cosine


_TRIG = Arithmetic(PREC)
_ASIN = tuple(I.of(Fraction(math.comb(2 * k, k), 4 ** k * (2 * k + 1))) for k in range(64))


def _cosine_share(u: Fraction) -> I:
    """2 asin(sqrt(u))/pi; reflect at 1/2 so the positive polynomial's tail is at most 2*u^len(_ASIN)."""
    if u > Fraction(1, 2):
        return I.of(1) - _cosine_share(1 - u)
    x = I.of(u)
    poly = I(I.of(0).lo, I.of(2).hi)
    for c in reversed(_ASIN):
        poly = c + x * poly
    return divide(I.of(2) * I(*_TRIG.sqrt(x)) * poly, I(*_TRIG.pi))


@dataclass(frozen=True)
class SchedulePiece:
    """A monotone linear or half-cosine arc, including constant arcs when the endpoint values coincide."""
    start: float
    end: float
    first: float
    last: float
    kind: Arc = Arc.LINEAR

    def __post_init__(self):
        if not all(math.isfinite(x) for x in (self.start, self.end, self.first, self.last)):
            raise ValueError("schedule endpoints must be finite")
        if not 0 <= self.start < self.end <= 1 or min(self.first, self.last) < 0:
            raise ValueError("schedule arcs need ordered times in [0, 1] and nonnegative values")
        object.__setattr__(self, "kind", Arc(self.kind))      # an unknown shape is refused by `Arc`

    def tail(self, value: float | Fraction) -> I:
        """Enclose the time remaining after an interior crossing."""
        u = (Fraction(value) - Fraction(self.last)) / (Fraction(self.first) - Fraction(self.last))
        duration = Fraction(self.end) - Fraction(self.start)
        return I.of(duration) * _cosine_share(u) if self.kind is Arc.COSINE else I.of(duration * u)


def schedule_tail(fmt: Format, weight_rms: float, peak_ratio: float, law: StepLaw, level: float,
                  shape: tuple[SchedulePiece, ...]) -> I:
    """Enclose the final stalled duration, allowing jumps between arcs. A Gaussian cutoff is bracketed at binary64
    resolution in input ratio (libm diagnostic); inversion propagates the bracket to duration, where its width
    depends on the arc. Constant steps refuse where strict and inclusive cutoffs give different durations."""
    if not math.isfinite(peak_ratio) or peak_ratio <= 0:
        raise ValueError("peak ratio must be positive and finite")
    if not shape or shape[0].start != 0 or shape[-1].end != 1:
        raise ValueError("schedule arcs must cover [0, 1]")
    if any(a.end != b.start for a, b in zip(shape, shape[1:])):
        raise ValueError("schedule arcs must join without gaps")
    peak = Fraction(peak_ratio)

    def invert(cutoff: Fraction, strict: bool) -> I:
        limit = cutoff / peak

        def moves(value: float) -> bool:
            return value >= limit if strict else value > limit

        for piece in reversed(shape):
            after = 1 - Fraction(piece.end)
            if moves(piece.last):
                return I.of(after)
            if moves(piece.first):
                if limit == piece.last:
                    return I.of(after)
                if limit == piece.first:
                    return I.of(1 - Fraction(piece.start))
                return I.of(after) + piece.tail(limit)
        return I.of(1)

    if law is StepLaw.CONSTANT:
        cutoff = _constant_cutoff(fmt, weight_rms, level)
        lower, upper = invert(cutoff, True), invert(cutoff, False)
        if lower != upper:
            raise DerivationError("a constant step at the stall cutoff has an undecided round-to-even tie")
        return lower
    near = stall_ratio(fmt, weight_rms, law, level)
    upper = math.nextafter(near, math.inf)
    lo_tail = invert(Fraction(near), False)
    hi_tail = invert(Fraction(upper), True) if math.isfinite(upper) else I.of(1)
    return I(lo_tail.lo, hi_tail.hi)
