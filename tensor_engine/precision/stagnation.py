"""Update stagnation: a weight stored in format F loses every step smaller than half its grid spacing.

Per entry (`stays`): under round-to-nearest-even, RN(w + d) = w iff -down/2 < d < up/2, where up = ulp(w) and down is the
spacing just below w (up/2 when |w| is a power of two above min_normal, else up); at d = up/2 or -down/2 it is a tie,
kept iff w's significand is even. Since ulp(w)/|w| lies in (u, 2u], a step with |d| < u|w|/2 always stalls and one with
|d| >= u|w| never does.

Per group (`unchanged_fraction`): for w ~ N(0, s^2) rounded to F and a symmetric step d independent of w with
G(x) = P(|d| < x), P(stays) = sum over binades [2^e, 2^(e+1)) (spacing h) of P(RN|w| in it) G(h/2), minus at its power of
two 2^e the mass P(RN|w| = 2^e) (G(h/2) - G(h/4)) / 2, plus P(RN|w| < min_normal) G(min_subnormal/2). Exact sums over the
format grid; only the two laws are assumptions.

Scaling (`ratio`): stored step / stored weight = (mu - alpha) - (weight - alpha), so the multiplier alpha cancels and the
ratio is gauge-invariant. The weight is its init part plus its grown part (`rules.ParamScales`), whose sum scales as the
larger exponent; mu is one step's effective entry scale for every optimizer (the calculus solved lr for it). Along batch
and tokens the step gains the schedule's `update` factor (lr times the transform output at its filtered moments) while the
weight is matched (iso-horizon), so it gains nothing.

Crossings (`stagnation`): the RMS ratio reaches u_F/2 (`threshold`), evaluated per axis at caller-supplied base values
only. Fixes (`fixes`) are data: each lowers the threshold or removes it in expectation.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import Stated
from ..calculus import Optimizer
from ..exponents import Scale, mono_max
from ..formats import FP32, Format
from ..sde import TrainingScale, Undetermined, parameter_exposures, schedule
from ..solve import Derivation
from .quantity import Quantity

GAUSSIAN_WEIGHTS = Stated("Gaussian stored weights",
                          "Stored weight entries are N(0, s^2) rounded to the format (exact at a Gaussian init).")
INDEPENDENT_STEP = Stated("step independent of the weight",
                          "Step entries are symmetric, independent of the weight entry (no decay term), and put no "
                          "atom on a half or quarter grid spacing.")
DOMINANT_PART = Stated("dominant weight part",
                       "The stored weight RMS scales as the larger of its init and grown parts.")
STEP_SCALE = Stated("step at peak lr",
                    "The base step RMS is taken at peak lr; along batch and tokens one step scales as the schedule's "
                    "lr times the transform output at its filtered moment scales (`sde.ScheduleExponents.update`).")


def stays(fmt: Format, w, delta) -> bool:
    """Whether round-to-nearest-even in ``fmt`` maps the representable ``w`` plus ``delta`` back to ``w``."""
    w, delta = Fraction(w), Fraction(delta)
    if w < 0:
        w, delta = -w, -delta
    up = fmt.ulp(w)
    if (w / up).denominator != 1 or w > fmt.max:
        raise ValueError(f"{w} is not representable in {fmt.name}")
    down = fmt.ulp(w - fmt.min_subnormal)
    if -down / 2 < delta < up / 2:
        return True
    return delta in (up / 2, -down / 2) and (w / up).numerator % 2 == 0


def unchanged_fraction(fmt: Format, weight_rms: float, abs_step_cdf: Callable[[float], float]) -> float:
    """P(an entry stays) under GAUSSIAN_WEIGHTS and INDEPENDENT_STEP; ``abs_step_cdf(x)`` = P(|step| < x)."""
    def mass(lo: float, hi: float) -> float:
        return (math.erf(hi / (weight_rms * math.sqrt(2))) - math.erf(lo / (weight_rms * math.sqrt(2))))

    tiny, normal = float(fmt.min_subnormal), float(fmt.min_normal)
    total = mass(0.0, normal - tiny / 2) * abs_step_cdf(tiny / 2)
    for e in range(round(math.log2(normal)), math.floor(math.log2(fmt.max)) + 1):
        edge = 2.0 ** e
        h = float(fmt.ulp(Fraction(2) ** e))
        below = h / 2 if edge > normal else h
        start = edge - below / 2
        total += mass(start, 2 * edge - h / 2) * abs_step_cdf(h / 2)
        if edge > normal:
            total -= mass(start, edge + h / 2) * (abs_step_cdf(h / 2) - abs_step_cdf(h / 4)) / 2
    return total


def threshold(fmt: Format) -> Fraction:
    """The step / weight RMS ratio below which a group stalls: u_F/2 (`stays`)."""
    return fmt.unit_roundoff / 2


def ratio(d: Derivation, optimizer: Optimizer,
          training: TrainingScale | Mapping[str, TrainingScale] | None = None
          ) -> dict[str, tuple[Scale, Undetermined | None]]:
    """Exponent of the stored step / weight RMS ratio per trainable parameter, with the batch/tokens part's reason when
    the schedule leaves it undetermined (the exponent then has no batch/tokens part)."""
    exposures = parameter_exposures(d.graph)
    result = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        scales = d.scales[name]
        exponent = r.mu - mono_max(part for part in (scales.sigma, scales.grown) if part is not None)
        unknown = None
        if isinstance(training, Mapping) and name not in training:
            raise ValueError(f"{name}: missing batch/duration assumptions")
        group = training[name] if isinstance(training, Mapping) else training
        if group:
            update = schedule(optimizer.rule_data_for(r.param, r.geometry), group, exposure=exposures[name]).update
            if isinstance(update, Undetermined):
                unknown = update
            else:
                exponent = exponent + update
        result[name] = (exponent, unknown)
    return result


@dataclass(frozen=True)
class Fix:
    name: str
    threshold: Fraction | None    # the ratio below which the fixed update still stalls; None: none in expectation
    condition: str


def fixes(fmt: Format) -> tuple[Fix, ...]:
    u = fmt.unit_roundoff
    return (
        Fix("fp32 master weights", threshold(FP32),
            "the step is applied to an fp32 copy and F holds only a cast of it; it holds while the ratio stays above "
            "the fp32 crossing"),
        Fix("Kahan-compensated update", u * u / 2,
            f"an F compensation c (|c| <= ulp(w)/2) stalls below ulp(c)/2 <= u^2 |w|, like a 2t-bit format; it needs "
            f"c normal: |w| >= min_normal / u = {float(fmt.min_normal / u):.3g}, below which steps under "
            f"{float(fmt.min_subnormal) / 2:.3g} stall"),
        Fix("stochastic rounding", None,
            "E[SR(w + d)] = w + d for every d, so no step stalls in expectation; each step adds per-entry variance at "
            "most ulp(w)^2 / 4 (rule 2)"),
    )


@dataclass(frozen=True)
class Stagnation:
    param: str
    format: Format
    ratio: Quantity                       # stored step / weight RMS at peak lr; base None: not supplied
    crossings: dict[str, float | None]    # axis -> size where the ratio reaches `threshold`
    fix_crossings: dict[str, dict[str, float | None]]    # fix name -> the same at its threshold
    why: tuple[str, ...]                  # why a crossing is None
    assumes: tuple[Stated, ...]


def stagnation(d: Derivation, optimizer: Optimizer, fmt: Format, base: Mapping[str, tuple[float, float]],
               base_sizes: Mapping[str, float],
               training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> list[Stagnation]:
    """One record per trainable parameter. ``base``: name -> (stored weight RMS, stored step RMS at peak lr) at
    ``base_sizes``; a parameter missing from it gets no crossings."""
    records = []
    for name, (exponent, unknown) in ratio(d, optimizer, training).items():
        weight_step = base.get(name)
        if weight_step and min(weight_step) <= 0:
            raise ValueError(f"{name}: base weight and step RMS must be positive, got {weight_step}")
        quantity = Quantity(exponent, None if weight_step is None else weight_step[1] / weight_step[0])
        why = [] if weight_step else ["no base weight and step RMS supplied"]
        if unknown is not None:
            why.append(f"batch and tokens: {unknown.reason}")
        axes = sorted(exponent.axes | set(base_sizes) | ({"batch", "tokens"} if unknown else set()))
        why += [f"{axis}: no base size" for axis in axes if axis not in base_sizes]

        def crossings(level) -> dict[str, float | None]:
            return {axis: None if axis not in base_sizes or (unknown and axis in ("batch", "tokens"))
                    else quantity.crossing(float(level), axis, base_sizes[axis]) for axis in axes}

        records.append(Stagnation(
            name, fmt, quantity, crossings(threshold(fmt)),
            {fix.name: crossings(fix.threshold) for fix in fixes(fmt) if fix.threshold is not None}, tuple(why),
            (GAUSSIAN_WEIGHTS, INDEPENDENT_STEP, DOMINANT_PART, STEP_SCALE)))
    return records


def schedule_tail(peak_ratio: float, level: float, shape: Callable[[float], float], points: int = 100_000) -> float:
    """The final fraction T of the run whose steps stall: shape(tau) * peak_ratio < level on all of (1 - T, 1], for a
    schedule shape on [0, 1] with shape = 1 at peak. Scanned on ``points`` cells, the boundary bisected (shape continuous
    there); a stretch that rises back above ``level`` inside one cell is not seen."""
    def stalls(tau: float) -> bool:
        return shape(tau) * peak_ratio < level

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
