"""Stochastic rounding (SR) of stored weights as a noise source beside the batch noise (`sde.schedule`).

SR of x between grid neighbours a <= |x| < b is unbiased with variance (|x| - a)(b - |x|). With w on the grid and
x = w + Δ normal, u|x| < b - a <= 2u|x| (u = `Format.unit_roundoff`), so Var_SR <= min(2u|x||Δ|, u^2 |x|^2)
(`STOCHASTIC_ROUNDING_VARIANCE`): relative, hence gauge-invariant. SR errors and batch noise are martingale increments,
so each accumulates as the sum of its per-step variances; the batch noise reaches the weight through the first-moment
filter (`RoundingNoise.accumulated`).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import GAUSSIAN_ENTRIES, Check, Stated, Unverifiable, beside
from ..calculus import Optimizer
from ..claims import STOCHASTIC_ROUNDING_VARIANCE
from ..errors import DerivationError
from ..exponents import Mono, Scale, is_mono
from ..formats import Format
from ..sde import TrainingScale, Undetermined, parameter_schedules
from ..solve import Derivation
from .quantity import Open, Quantity, scheduled, weight_scale
from .stagnation import INDEPENDENT_STEP, StepLaw

NORMAL_RANGE_BEYOND_SAMPLE = Stated("normal-range storage beyond the sample", "the stepped values w + Δ of every "
                                    "size and step stay normal numbers of the format: entries shrink with width, so "
                                    "larger builds and later steps reach subnormals.", unverifiable=Unverifiable.LIMIT)
NORMAL_RANGE = Stated("normal-range storage", "For the bound: the stepped values w + Δ are normal numbers of the "
                      "format (no subnormal spacing, no overflow), so the grid spacing is relative: after the first "
                      "executed step at the base build every nonzero one is; Gaussian entries below min_normal "
                      "violate it, materially for fp16, e5m2 and e4m3.", check=Check("normal_range"),
                      remainder=NORMAL_RANGE_BEYOND_SAMPLE)
RMS_READING = Stated("SR bound at RMS values", "The pointwise bound min(2u|x||Δ|, u^2 x^2) at x = w + Δ is read at "
                     "RMS values with |x| the stored weight RMS: the mean over entries is at most min(2u rms(x) "
                     "rms(Δ), u^2 rms(x)^2) (Cauchy-Schwarz) and rms(x)^2 = rms(w)^2 + rms(Δ)^2 under "
                     "INDEPENDENT_STEP, so the reading needs the step RMS small against the weight RMS (else it "
                     "is low by up to a factor 1 + (Δ/w)^2).", unverifiable=Unverifiable.IDEALISED)
NOISE_ENTRY_SCALE = Stated("batch-noise entry scale", "The step's batch-noise part has the step's width and depth "
                           "entry exponents; their ratio is a base-point constant.", unverifiable=Unverifiable.LIMIT)
ROUNDING_POSITION = Stated("rounding position", "The rounding position is frac(|Δ| / ulp) at the stepped value's "
                           "spacing: exact when w and w + Δ share a binade, and uniform in the many-ulp limit of a "
                           "continuous step law otherwise (a constant |Δ| of many ulps has no uniform position across "
                           "a binade change). It is a property of the step law the caller states (`StepLaw`, read at "
                           "RMS values), not of an executed step, so no read of the user's steps establishes it.",
                           unverifiable=Unverifiable.IDEALISED)


def neighbours(fmt: Format, x: Fraction) -> tuple[Fraction, Fraction]:
    """The grid magnitudes a <= |x| < b (a = |x| on the grid); |x| at most ``fmt.max``."""
    magnitude = abs(Fraction(x))
    if magnitude > fmt.max:
        raise ValueError(f"{x} overflows {fmt.name}")
    spacing = fmt.ulp(magnitude)
    low = math.floor(magnitude / spacing) * spacing
    return low, low + spacing


def sr_variance(fmt: Format, x: Fraction) -> Fraction:
    """Exact variance (|x| - a)(b - |x|) of stochastically rounding x."""
    low, high = neighbours(fmt, x)
    return STOCHASTIC_ROUNDING_VARIANCE.evaluate(magnitude=abs(Fraction(x)), low=low, high=high)


def grid(x, fmt: Format):
    """(|x|, a, b - a) of a float32 or float64 tensor's entries on the ``fmt`` grid, in float64 (exact)."""
    import torch
    magnitude = x.double().abs()
    _, exponent = torch.frexp(magnitude)
    spacing = torch.ldexp(torch.ones_like(magnitude), exponent - fmt.significand_bits)
    spacing = spacing.clamp(min=float(fmt.min_subnormal))
    return magnitude, torch.floor(magnitude / spacing) * spacing, spacing


def stochastic_round(x, fmt: Format, generator):
    """SR of each entry of a float32 or float64 tensor to ``fmt``, in float64 (exact); |x| at most ``fmt.max``."""
    import torch
    magnitude, low, spacing = grid(x, fmt)
    up = torch.rand(x.shape, generator=generator, dtype=torch.float64) < (magnitude - low) / spacing
    return torch.sign(x.double()) * (low + up * spacing)


def rounding_variance(x, fmt: Format):
    """`sr_variance` of each entry of a float32 or float64 tensor, in float64 (exact for float32 entries)."""
    magnitude, low, spacing = grid(x, fmt)
    return STOCHASTIC_ROUNDING_VARIANCE.evaluate(magnitude=magnitude, low=low, high=low + spacing)


def _position_variance(r: float, law: StepLaw) -> float:
    """E[theta (1 - theta)] for theta = frac(|Δ| / ulp) and |Δ| = r ulp times the law's unit-RMS magnitude."""
    if law is StepLaw.CONSTANT:
        theta = r - math.floor(r)
        return theta * (1 - theta)
    if r >= 1:     # Fourier series of theta (1 - theta) under the Gaussian characteristic function
        return 1 / 6 - sum(math.exp(-2 * (math.pi * k * r) ** 2) / (math.pi * k) ** 2 for k in range(1, 6))
    phi = lambda t: math.exp(-t * t / 2) / math.sqrt(2 * math.pi)
    cdf = lambda t: (1 + math.erf(t / math.sqrt(2))) / 2
    total = 0.0
    for j in range(math.ceil(12 * r) + 1):     # half-normal partial moments over [j, j + 1)
        lo, hi = j / r, (j + 1) / r
        m0 = 2 * (cdf(hi) - cdf(lo))
        m1 = 2 * r * (phi(lo) - phi(hi))
        m2 = r * r * (m0 + 2 * (lo * phi(lo) - hi * phi(hi)))
        total += -m2 + (2 * j + 1) * m1 - j * (j + 1) * m0
    return total


def expected_variance(fmt: Format, weight_rms: float, step_rms: float, law: StepLaw) -> float:
    """Mean SR variance per entry for Gaussian stored weights of RMS ``weight_rms`` and independent steps of RMS
    ``step_rms`` under ``law``, summed over the binades of the stepped value w + Δ (subnormals at their fixed
    spacing). The CONSTANT law is not covered at steps of many ulps (`ROUNDING_POSITION`; off by up to 6%)."""
    def tail(c: float) -> float:     # P(|w + Δ| >= c)
        if law is StepLaw.GAUSSIAN:
            return math.erfc(c / math.sqrt(2 * (weight_rms ** 2 + step_rms ** 2)))
        return sum(math.erfc((c + shift) / (weight_rms * math.sqrt(2))) for shift in (step_rms, -step_rms)) / 2

    # binades from 2^-60 to 2^8 times the RMS: the Gaussian mass outside is below 1e-17 relative to the total
    lowest = round(math.log2(fmt.min_normal))
    bottom = max(math.floor(math.log2(weight_rms)) - 60, lowest)
    total = 0.0
    if bottom == lowest:
        spacing = float(fmt.min_subnormal)
        total += (1 - tail(float(fmt.min_normal))) * spacing ** 2 * _position_variance(step_rms / spacing, law)
    for e in range(bottom, math.floor(math.log2(weight_rms)) + 8):
        spacing = 2.0 ** (e + 1 - fmt.significand_bits)
        total += (tail(2.0 ** e) - tail(2.0 ** (e + 1))) * spacing ** 2 * _position_variance(step_rms / spacing, law)
    return total


@dataclass(frozen=True)
class RoundingNoise:
    """Per-step SR variance of a parameter's stored entries against the lifetime diffusion of its step's batch noise.

    ``weight``, ``update`` and ``diffusion`` are the stored weight's entry RMS, one step's entry RMS and the RMS
    lifetime displacement of one step's batch noise, all at constant peak lr; |W| stands for the stepped |w + Δ|, read
    as ``weight`` (`RMS_READING`)."""
    param: str
    format: Format
    weight: Quantity | Undetermined
    update: Quantity | Undetermined
    diffusion: Quantity | Undetermined
    steps: Mono      # T: each accumulated diffusion is the sum of T per-step variances
    memory: Mono     # exponent of (1 - beta1) T, the first-moment filter's memory in units of the run
    assumes: tuple[Stated, ...]

    def __post_init__(self):
        # a collection point: the record is a report of its own (`precision.lint`), not collected into a derivation
        object.__setattr__(self, "assumes", beside(self.assumes))

    def _known(self) -> tuple[Quantity, Quantity, Quantity] | Undetermined:
        for part in (self.weight, self.update, self.diffusion):
            if isinstance(part, Undetermined):
                return part
        return self.weight, self.update, self.diffusion

    def _bound(self) -> tuple[float, float]:
        """(linear u, square u^2): Var_SR <= min(linear u |x||Δ|, square u^2 |x|^2) at |x| = |W|, |Δ| = the step."""
        u = self.format.unit_roundoff
        return (float(STOCHASTIC_ROUNDING_VARIANCE.value("linear") * u),
                float(STOCHASTIC_ROUNDING_VARIANCE.value("square") * u ** 2))

    @staticmethod
    def _pieces(known: tuple[Quantity, Quantity, Quantity]) -> tuple[Scale, Scale]:
        w, du, s = (part.exponent for part in known)
        return w + du - s * 2, w * 2 - s * 2

    @property
    def exponents(self) -> tuple[Scale, Scale, tuple[Open, ...]] | Undetermined:
        """Exponents at constant lr of the ratio bound in the small-update (|Δ| < u|W|/2) and large-update regimes
        (piecewise when an input is: no crossing, read per axis), and the axes the inputs are open along, one `Open`
        per reason (the pieces have no part along them); undetermined when an input is."""
        known = self._known()
        if isinstance(known, Undetermined):
            return known
        axes: dict[Undetermined, frozenset[str]] = {}
        for part in known:
            if part.open:
                axes[part.open.why] = axes.get(part.open.why, frozenset()) | part.open.axes
        return *self._pieces(known), tuple(Open(opened, why) for why, opened in axes.items())

    def variance(self, ratios: Mapping[str, float], lr_scale: float = 1.0, law: StepLaw | None = None) -> float:
        """Per-entry SR variance at the sizes and lr scale: the bound (`RMS_READING`), or its expectation under ``law``
        (`expected_variance`: GAUSSIAN_ENTRIES, INDEPENDENT_STEP, ROUNDING_POSITION)."""
        known = self._known()
        if isinstance(known, Undetermined):
            raise DerivationError(f"{self.param}: {known}")
        w, du = known[0].at(ratios), known[1].at(ratios) * lr_scale
        if law is not None:
            return expected_variance(self.format, w, du, law)
        linear, square = self._bound()
        return min(linear * w * du, square * w ** 2)

    def ratio(self, ratios: Mapping[str, float], law: StepLaw | None = None) -> float:
        """SR variance over the step's batch diffusion at the sizes, at constant lr and away from the run's end."""
        return self.variance(ratios, 1.0, law) / self.diffusion.at(ratios) ** 2

    def accumulated(self, ratios: Mapping[str, float], shape: Callable[[float], float], memory: float,
                    law: StepLaw | None = None, points: int = 10_000) -> float:
        """Accumulated SR variance over accumulated batch diffusion for an lr schedule shape on [0, 1] (1 at peak).
        ``memory`` is (1 - beta1) T at the base sizes (a caller input; it scales with ``self.memory``): each step's
        noise reaches the weight through the geometric filter e^(-c tau) of unit weight, over the lr still ahead,
        truncated at the run's end. Midpoint rule on ``points`` cells."""
        scales = [shape((k + 0.5) / points) for k in range(points)]
        keep = math.exp(-memory * self.memory.value(ratios) / points)
        reach, seen = 0.0, []
        for s in reversed(scales):     # w_k = (1 - q) s_k + q w_(k+1), w = 0 past the end
            reach = (1 - keep) * s + keep * reach
            seen.append(reach)
        return (sum(self.variance(ratios, s, law) for s in scales)
                / sum((self.diffusion.at(ratios) * w) ** 2 for w in seen))

    def crossings(self, axis: str, base_size: float, threshold: float = 1.0) -> tuple[float, ...] | None:
        """Sizes along ``axis`` (other axes at base) where the constant-lr ratio bound equals ``threshold``; None
        without base values, with an input undetermined along ``axis`` or piecewise (no single power law). The
        regime pieces are filtered in floats (a 1e-9 log tolerance): approximate sizes, not certified."""
        known = self._known()
        if (isinstance(known, Undetermined) or None in (part.base for part in known)
                or any(part.open and axis in part.open.axes or not is_mono(part.exponent) for part in known)):
            return None
        w, du, s = known
        linear, square = self._bound()
        small, large = self._pieces(known)
        pieces = (Quantity(small, linear * w.base * du.base / s.base ** 2),
                  Quantity(large, square * (w.base / s.base) ** 2))
        at_base = dict.fromkeys(small.axes | large.axes | {axis}, 1.0)
        sizes = {piece.crossing(threshold, axis, base_size) for piece in pieces} - {None}
        return tuple(sorted(size for size in sizes if abs(math.log(
            self.ratio({**at_base, axis: size / base_size}) / threshold)) <= 1e-9))


def rounding_noise(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                   fmt: Format, base: Mapping[str, tuple[float, float, float]] | None = None
                   ) -> dict[str, RoundingNoise]:
    """One record per trained parameter; ``base`` maps a parameter to its (weight, update, diffusion) values at the
    base sizes and peak lr, which the caller measures (none are guessed)."""
    result = {}
    for name, s in parameter_schedules(d, optimizer, training).items():
        values = (base or {}).get(name, (None, None, None))
        weight, step = weight_scale(d, name), d.params[name].mu
        parts = (weight if isinstance(weight, Undetermined) else Quantity(weight, values[0]),
                 scheduled(step, s.update, s.axes, values[1]), scheduled(step, s.step_diffusion, s.axes, values[2]))
        result[name] = RoundingNoise(name, fmt, *parts, s.steps, s.one_minus_beta1 + s.steps,
                                     (NORMAL_RANGE, RMS_READING, NOISE_ENTRY_SCALE, GAUSSIAN_ENTRIES,
                                      INDEPENDENT_STEP, ROUNDING_POSITION, *s.assumes))
    return result
