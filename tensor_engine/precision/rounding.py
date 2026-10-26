"""Stochastic rounding (SR) of stored weights as a noise source beside the batch noise (`sde.schedule`).

Exact law. A value x with grid neighbours a <= |x| < b rounds its magnitude to b with probability (|x| - a)/(b - a),
else to a, so E[SR(x)] = x exactly: a stored step w -> SR(w + Δ) keeps the update Δ in expectation (no stagnation in
mean; the round-to-nearest loss is `precision.stagnation`'s). Its variance is (|x| - a)(b - |x|) <= (b - a)^2/4. With
w on the grid, min(|x| - a, b - |x|) <= |Δ|, so the variance is at most (b - a) min(|Δ|, (b - a)/4). For normal x,
with u = 2^-t (`Format.unit_roundoff`), u|x| < b - a <= 2u|x|, hence

    Var_SR <= min(2u|x||Δ|, u^2 |x|^2),

which also bounds the entry average with RMS values (Cauchy-Schwarz). The u^2|w|^2/4 of task 16 holds with machine
epsilon 2u in place of u; with u = 2^-t the factor is 1 (approached just above a power of two). The bound is relative,
so it is gauge-invariant in the normal range and is read in effective units.

SR errors and the batch noise are martingale increments, so each accumulates as the sum of its per-step variances. At
lr scale s(tau) on a run of T steps the SR variance is ~ s in the small-update regime and s^0 in the large-update one,
the batch diffusion ~ s^2: the accumulated ratio is int min(R_small s, R_large) / int s^2 (`RoundingNoise.accumulated`),
and the local ratio diverges like 1/s in a schedule's decaying tail.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import Stated
from ..calculus import Optimizer
from ..exponents import Mono
from ..formats import Format
from ..sde import STEP_DIFFUSION_RESPONSE, TrainingScale, Undetermined, parameter_exposures, schedule
from ..solve import Derivation
from .quantity import Quantity
from .stagnation import GAUSSIAN_WEIGHTS, INDEPENDENT_STEP, StepLaw

NORMAL_RANGE = Stated("normal-range storage", "Stored weights and their stepped values are normal numbers of the "
                      "format (no subnormal spacing, no overflow), so the grid spacing is relative to the value.")
NOISE_ENTRY_SCALE = Stated("batch-noise entry scale", "The step's batch-noise part has the step's width and depth "
                           "entry exponents; their ratio is a base-point constant.")
ROUNDING_POSITION = Stated("rounding position", "The rounding position is frac(|Δ| / ulp) at the stepped value's "
                           "spacing: exact when w and w + Δ share a binade, and uniform in the many-ulp limit of a "
                           "continuous step law otherwise (a constant |Δ| of many ulps has no uniform position across "
                           "a binade change).")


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
    return (abs(Fraction(x)) - low) * (high - abs(Fraction(x)))


def grid(x, fmt: Format):
    """(|x|, a, b - a) of a float32 tensor's entries on the ``fmt`` grid, in float64 (exact)."""
    import torch
    magnitude = x.double().abs()
    _, exponent = torch.frexp(magnitude)
    spacing = torch.ldexp(torch.ones_like(magnitude), exponent - fmt.significand_bits)
    spacing = spacing.clamp(min=float(fmt.min_subnormal))
    return magnitude, torch.floor(magnitude / spacing) * spacing, spacing


def stochastic_round(x, fmt: Format, generator):
    """SR of each entry of a float32 tensor to ``fmt``, in float64 (exact); |x| at most ``fmt.max``."""
    import torch
    magnitude, low, spacing = grid(x, fmt)
    up = torch.rand(x.shape, generator=generator, dtype=torch.float64) < (magnitude - low) / spacing
    return torch.sign(x.double()) * (low + up * spacing)


def rounding_variance(x, fmt: Format):
    """`sr_variance` of each entry of a float32 tensor, in float64 (exact)."""
    magnitude, low, spacing = grid(x, fmt)
    return (magnitude - low) * (low + spacing - magnitude)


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
    spacing)."""
    def tail(c: float) -> float:     # P(|w + Δ| >= c)
        if law is StepLaw.GAUSSIAN:
            return math.erfc(c / math.sqrt(2 * (weight_rms ** 2 + step_rms ** 2)))
        return sum(math.erfc((c + shift) / (weight_rms * math.sqrt(2))) for shift in (step_rms, -step_rms)) / 2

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
    lifetime displacement of one step's batch noise, all at peak lr; |W| stands for the stepped |w + Δ|."""
    param: str
    format: Format
    weight: Quantity | Undetermined
    update: Quantity | Undetermined
    diffusion: Quantity | Undetermined
    steps: Mono     # T: each accumulated diffusion is the sum of T per-step variances
    assumes: tuple[Stated, ...]

    def _known(self) -> tuple[Quantity, Quantity, Quantity] | Undetermined:
        for part in (self.weight, self.update, self.diffusion):
            if isinstance(part, Undetermined):
                return part
        return self.weight, self.update, self.diffusion

    @property
    def exponents(self) -> tuple[Mono, Mono] | Undetermined:
        """Exponents at constant lr of the ratio bound in the small-update (|Δ| < u|W|/2) and large-update regimes."""
        known = self._known()
        if isinstance(known, Undetermined):
            return known
        w, du, s = (part.exponent for part in known)
        return w + du - s * 2, w * 2 - s * 2

    def variance(self, ratios: Mapping[str, float], lr_scale: float = 1.0, law: StepLaw | None = None) -> float:
        """Per-entry SR variance at the sizes and lr scale: the bound, or its expectation under ``law``
        (`expected_variance`: GAUSSIAN_WEIGHTS, INDEPENDENT_STEP, ROUNDING_POSITION)."""
        known = self._known()
        if isinstance(known, Undetermined):
            raise ValueError(f"{self.param}: {known}")
        w, du = known[0].at(ratios), known[1].at(ratios) * lr_scale
        u = float(self.format.unit_roundoff)
        return min(2 * u * w * du, (u * w) ** 2) if law is None else expected_variance(self.format, w, du, law)

    def ratio(self, ratios: Mapping[str, float], lr_scale: float = 1.0, law: StepLaw | None = None) -> float:
        """SR variance over the step's batch diffusion at the sizes and lr scale."""
        return self.variance(ratios, lr_scale, law) / (self.diffusion.at(ratios) * lr_scale) ** 2

    def accumulated(self, ratios: Mapping[str, float], shape: Callable[[float], float], law: StepLaw | None = None,
                    points: int = 10_000) -> float:
        """Accumulated SR variance over accumulated batch diffusion for an lr schedule shape on [0, 1] (1 at peak),
        midpoint rule on ``points`` cells."""
        scales = [shape((k + 0.5) / points) for k in range(points)]
        return (sum(self.variance(ratios, s, law) for s in scales)
                / sum((self.diffusion.at(ratios) * s) ** 2 for s in scales))

    def crossings(self, axis: str, base_size: float, threshold: float = 1.0) -> tuple[float, ...] | None:
        """Sizes along ``axis`` (other axes at base) where the constant-lr ratio bound equals ``threshold``; None
        without base values or with an undetermined input."""
        known = self._known()
        if isinstance(known, Undetermined) or None in (part.base for part in known):
            return None
        w, du, s = known
        u = float(self.format.unit_roundoff)
        small, large = self.exponents
        pieces = (Quantity(small, 2 * u * w.base * du.base / s.base ** 2), Quantity(large, (u * w.base / s.base) ** 2))
        at_base = dict.fromkeys(small.axes | large.axes | {axis}, 1.0)
        sizes = {piece.crossing(threshold, axis, base_size) for piece in pieces} - {None}
        return tuple(sorted(size for size in sizes if abs(math.log(
            self.ratio({**at_base, axis: size / base_size}) / threshold)) <= 1e-9))


def _quantity(name: str, exponent, value: float | None) -> Quantity | Undetermined:
    if isinstance(exponent, Undetermined):
        return exponent
    if not isinstance(exponent, Mono):
        return Undetermined(f"{name}: exponent {exponent} is an envelope, not one power law")
    return Quantity(exponent, value)


def rounding_noise(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                   fmt: Format, base: Mapping[str, tuple[float, float, float]] | None = None
                   ) -> dict[str, RoundingNoise]:
    """One record per trained parameter; ``base`` maps a parameter to its (weight, update, diffusion) values at the
    base sizes and peak lr, which the caller measures (none are guessed)."""
    exposures = parameter_exposures(d.graph)
    result = {}
    for name, r in d.params.items():
        if r.mu is None:
            continue
        group = training[name] if isinstance(training, Mapping) else training
        s = schedule(optimizer.rule_data_for(r.param, r.geometry), group, exposure=exposures[name])
        grown = d.scales[name].grown
        weight = grown if r.sigma is None else r.sigma.max(grown)
        values = (base or {}).get(name, (None, None, None))
        exponents = (weight, *(part if isinstance(part, Undetermined) else r.mu + part
                               for part in (s.update, s.step_diffusion)))
        parts = [_quantity(name, exponent, value) for exponent, value in zip(exponents, values)]
        result[name] = RoundingNoise(name, fmt, *parts, s.steps,
                                     (NORMAL_RANGE, NOISE_ENTRY_SCALE, STEP_DIFFUSION_RESPONSE, GAUSSIAN_WEIGHTS,
                                      INDEPENDENT_STEP, ROUNDING_POSITION, *s.assumes))
    return result
