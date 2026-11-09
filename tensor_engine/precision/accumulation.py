"""Rounding error of the sums ops compute (`Primitive.accumulations`) when the ACCUMULATOR is a given format.

Recursive summation errs by sum_j delta_j t_j (t_j: step j's exact sum, |delta_j| <= u). With partial sums no larger
than the result (`BOUNDED_PARTIAL_SUMS`) the error relative to the result is at most u_r K in mean |.| for any rounding,
and u sqrt(K) in rms when the errors are mean independent (round to nearest under `MEAN_INDEPENDENT_ROUNDING`;
stochastic rounding exactly, E delta^2 <= u^2), whatever the sum's coherence. The coherence (gain R) sets where round to
nearest stagnates (`docs/papers/higham_mary.md`). Most kernels accumulate low-precision products in fp32; a bf16 / fp16
accumulator is the case these crossings describe.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction

from .. import measurable
from ..assumptions import BOUNDED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING, Choice, Stated
from ..claims import ROUND_NEAREST_STALL
from ..exponents import Mono, Scale
from ..formats import Format
from ..primitives import of
from ..primitives.base import Accumulation
from .quantity import Quantity


class Rounding(Choice):
    NEAREST = "nearest"
    STOCHASTIC = "stochastic"


@dataclass(frozen=True)
class AccumulationError:
    """One sum's relative error with a ``format`` accumulator; base values are the bounds at the caller's K0."""
    op: str                     # the op's output tensor
    sum: Accumulation
    format: Format
    rounding: Rounding
    error: Quantity             # rms error relative to the result's rms (mean-independent errors)
    worst: Quantity             # mean |error| relative to the result's rms, for any rounding: u_r K (u_r = 2u: SR)
    swamping: Quantity | None   # round to nearest: move u |result| / |term| (ROUND_NEAREST_STALL), exponent gain R
    stated: tuple[Stated, ...]
    rho: Fraction | None = None         # round to nearest: the gain is K^rho (`_gain_fraction`)
    why: str | None = None              # round to nearest: why the gain is no power of K

    def breaks(self, tolerance: float, axis: str, base_size: float) -> float | None:
        """An UPPER BOUND on the safe size along ``axis`` of a ``format`` accumulator: where ``error`` reaches
        ``tolerance``, or round to nearest stagnates first (`ROUND_NEAREST_STALL`: no term t is absorbed into a normal
        partial sum s while |t| > u|s|, read at RMS values with |s| <= |result| (`BOUNDED_PARTIAL_SUMS`); past it a
        typical term can be absorbed, the half spacing being in (u|s|/2, u|s|]; certainly once u|s| > 2|t|, and earlier
        for terms with mass near zero).
        None when neither grows along ``axis`` or a base value is missing."""
        crossings = [self.error.crossing(tolerance, axis, base_size)]
        if self.swamping is not None:
            crossings.append(self.swamping.crossing(1.0, axis, base_size))
        found = [size for size in crossings if size is not None]
        return min(found) if found else None


def accumulation_errors(d, fmt: Format, rounding: Rounding | str,
                        base_lengths: Mapping[tuple[str, str], int] | None = None) -> tuple[AccumulationError, ...]:
    """Every sum of the derivation ``d``'s graph with an ``fmt`` accumulator; ``base_lengths``: (op output, sum's
    ``what``) -> its number of terms at the base sizes. An op whose sums are not declared raises."""
    facts = measurable.of_derivation(d)
    return tuple(e for op in d.graph.ops for e in op_errors(d, op, fmt, rounding, base_lengths, facts))


def op_errors(d, op, fmt: Format, rounding: Rounding | str, base_lengths: Mapping[tuple[str, str], int] | None = None,
              facts: measurable.Facts | None = None) -> tuple[AccumulationError, ...]:
    """`accumulation_errors` of one op of ``d``'s graph (``facts``: its `measurable.of_derivation`)."""
    rounding, base_lengths = Rounding(rounding), base_lengths or {}
    found = measurable.discharged(op, facts or measurable.of_derivation(d))     # readings certified at this use
    return tuple(_error(op.output.name, replace(s, assumes=tuple(a for a in s.assumes if a not in found)), fmt, rounding,
                        base_lengths.get((op.output.name, s.what)))
                 for s in of(op).accumulations(op, d))


def _error(op: str, s: Accumulation, fmt: Format, rounding: Rounding, base: int | None) -> AccumulationError:
    k, gain = s.length, s.gain
    if not ((k / 2).le(gain) and gain.le(k)):
        raise ValueError(f"{op} {s.what}: gain {gain} outside [K/2, K] for K = {k}: a sum cancelling beyond "
                         "independent terms has partial sums larger than its result (not `BOUNDED_PARTIAL_SUMS`)")
    u = float(fmt.unit_roundoff)
    nearest = rounding == Rounding.NEAREST
    error = Quantity(k / 2, None if base is None else u * math.sqrt(base))
    worst = Quantity(k, None if base is None else (u if nearest else 2 * u) * base)
    stated = s.assumes + (BOUNDED_PARTIAL_SUMS,) + ((MEAN_INDEPENDENT_ROUNDING,) if nearest else ())
    if not nearest:
        return AccumulationError(op, s, fmt, rounding, error, worst, None, stated)
    rho, why = _gain_fraction(gain, k)
    move = float(ROUND_NEAREST_STALL.value("move"))
    swamping = Quantity(gain, None if base is None or rho is None else move * u * base ** float(rho))
    return AccumulationError(op, s, fmt, rounding, error, worst, swamping, stated, rho, why)


def _gain_fraction(gain: Scale, k: Mono) -> tuple[Fraction | None, str | None]:
    """rho with gain = rho K, which gives |result| / |term| = K0^rho at the base; else None and why."""
    if not k.powers:
        return None, "a fixed-size sum: its gain's base value is not determined by exponents"
    if not isinstance(gain, Mono):
        return None, f"a piecewise gain {gain}: no single power of K0"
    axis, power = k.powers[0]
    rho = Fraction(gain.get(axis)) / power
    if gain != k * rho:
        return None, f"gain {gain} is not a power of K = {k}"
    return rho, None
