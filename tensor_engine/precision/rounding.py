"""Stochastic rounding (SR) of stored weights as a noise source beside the update's batch noise (`sde.schedule`).

Exact law. A value x with grid neighbours a <= |x| < b rounds its magnitude to b with probability (|x| - a)/(b - a),
else to a, so E[SR(x)] = x exactly: a stored step w -> SR(w + Δ) keeps the update Δ in expectation (no stagnation in
mean; the round-to-nearest loss is `precision.stagnation`'s). Its variance is (|x| - a)(b - |x|) <= (b - a)^2/4. With
w on the grid, min(|x| - a, b - |x|) <= |Δ|, so the variance is at most (b - a) min(|Δ|, (b - a)/4). For normal x,
with u = 2^-t (`Format.unit_roundoff`), u|x| < b - a <= 2u|x|, hence

    Var_SR <= min(2u|x||Δ|, u^2 |x|^2),

which also bounds the entry average with RMS values (Cauchy-Schwarz). The u^2|w|^2/4 of task 16 holds with machine
epsilon 2u in place of u; with u = 2^-t the factor is 1 (approached just above a power of two).

SR errors are martingale increments, so their accumulated variance over T steps is T times the per-step one, as for the
batch noise; the ratio of the two diffusions is the per-step ratio. The grid is relative, so in the normal range the
gauge multiplier cancels and everything is read in effective units.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import Stated
from ..calculus import Optimizer
from ..exponents import Mono
from ..formats import Format
from ..sde import UPDATE_NOISE_RESPONSE, TrainingScale, Undetermined, parameter_exposures, schedule
from ..solve import Derivation
from .quantity import Quantity

NORMAL_RANGE = Stated("normal-range storage", "Stored weights and their updated values are normal numbers of the "
                      "format (no subnormal spacing, no overflow), so the grid spacing is relative to the value.")
NOISE_ENTRY_SCALE = Stated("batch-noise entry scale", "The update's batch-noise part has the update's width and depth "
                           "entry exponents; their ratio is a base-point constant.")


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


@dataclass(frozen=True)
class RoundingNoise:
    """Per-step SR variance of a parameter's stored entries against its update's batch-noise variance.

    ``weight``, ``update`` and ``noise`` are the stored weight's entry RMS, the executed per-step update's entry RMS and
    the update's per-step batch-noise std; the ratio is the bound min(2u|W||Δ|, u^2|W|^2) / σ^2, |W| standing for the
    stepped |w + Δ|."""
    param: str
    format: Format
    weight: Quantity | Undetermined
    update: Quantity | Undetermined
    noise: Quantity | Undetermined
    steps: Mono     # T: each accumulated diffusion is T times its per-step variance
    assumes: tuple[Stated, ...]

    def _pieces(self) -> tuple[Quantity, Quantity] | Undetermined:
        """The ratio bound's small-update (|Δ| < u|W|/2) and large-update terms."""
        for part in (self.weight, self.update, self.noise):
            if isinstance(part, Undetermined):
                return part
        u = float(self.format.unit_roundoff)
        w, du, s = self.weight, self.update, self.noise
        known = None not in (w.base, du.base, s.base)
        return (Quantity(w.exponent + du.exponent - s.exponent * 2,
                         2 * u * w.base * du.base / s.base ** 2 if known else None),
                Quantity(w.exponent * 2 - s.exponent * 2, (u * w.base / s.base) ** 2 if known else None))

    @property
    def exponents(self) -> tuple[Mono, Mono] | Undetermined:
        """Exponents of the ratio in the small- and large-update regimes."""
        pieces = self._pieces()
        return pieces if isinstance(pieces, Undetermined) else tuple(piece.exponent for piece in pieces)

    def ratio(self, ratios: Mapping[str, float]) -> float:
        """The ratio bound at the given size ratios; needs base values."""
        pieces = self._pieces()
        if isinstance(pieces, Undetermined):
            raise ValueError(f"{self.param}: {pieces}")
        return min(piece.at(ratios) for piece in pieces)

    def crossings(self, axis: str, base_size: float, threshold: float = 1.0) -> tuple[float, ...] | None:
        """Sizes along ``axis`` (other axes at base) where the ratio bound equals ``threshold``; None without base
        values or with an undetermined input."""
        pieces = self._pieces()
        if isinstance(pieces, Undetermined) or pieces[0].base is None:
            return None
        at_base = dict.fromkeys(pieces[0].exponent.axes | pieces[1].exponent.axes, 1.0)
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
    """One record per trained parameter; ``base`` maps a parameter to its (weight, update, noise) values at the base
    sizes, which the caller measures (none are guessed)."""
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
                               for part in (s.update, s.update_noise)))
        parts = [_quantity(name, exponent, value) for exponent, value in zip(exponents, values)]
        result[name] = RoundingNoise(name, fmt, *parts, s.steps,
                                     (NORMAL_RANGE, NOISE_ENTRY_SCALE, UPDATE_NOISE_RESPONSE, *s.assumes))
    return result
