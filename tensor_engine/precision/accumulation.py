"""Rounding error of the growing sums ops compute (`Primitive.accumulations`) when accumulated in a number format.

Recursive summation of K terms with fl(a + b) = (a + b)(1 + delta) has the exact error sum_j delta_j t_j, t_j the exact
sum of step j's computed operands. Relative to the result, with E t_j^2 <= (j/K) E s_K^2
(`EQUICORRELATED_PARTIAL_SUMS`):

* any rounding: mean |error| <= u_r sum_j rms(t_j) <= u_r K rms(s_K) (exponent K), u_r = u for round to nearest and 2u
  for stochastic rounding (`docs/papers/connolly_higham_mary.md` (2.4b));
* mean-independent errors with E[delta^2 | past] <= u^2 (round to nearest under `MEAN_INDEPENDENT_ROUNDING`; stochastic
  rounding exactly, its variance being at most spacing^2/4 <= u^2 x^2): the error is a martingale, so
  rms error <= u sqrt(sum_j E t_j^2) <= u sqrt((K + 1)/2) rms(s_K) (exponent K/2).

Neither depends on how coherent the sum is: an independent sum's partial sums shrink with its result. The coherence
(the sum's ``gain`` R, |result| / |term|) sets where round to nearest stagnates: once a term is below u of the partial
sum it is rounded away and the mean-independence model fails (`docs/papers/higham_mary.md`, nonzero-mean errors), at
u K^R = 1, after K ~ 1/u terms for an aligned sum and K ~ 1/u^2 for an independent one. Stochastic rounding does not
stagnate. A sum cancelling beyond an independent one (R < K/2) is outside the partial-sum law and is rejected.

Values at the base sizes need the sum's length there (``base_lengths``, from the caller); without one no crossing is
evaluated. Other summation orders (blocked, pairwise, wider accumulators) have smaller partial sums.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from ..assumptions import EQUICORRELATED_PARTIAL_SUMS, MEAN_INDEPENDENT_ROUNDING, Choice, Stated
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
    """One sum's relative error in ``format`` (`Quantity`s: exact exponent, value at the base length if supplied)."""
    op: str                     # the op's output tensor
    sum: Accumulation
    format: Format
    rounding: Rounding
    error: Quantity             # rms error relative to the result's rms
    worst: Quantity             # mean |error| relative to the result's rms, for any rounding
    swamping: Quantity | None   # round to nearest: u |result| / |term|; at 1 terms start to be rounded away
    stated: tuple[Stated, ...]

    def breaks(self, tolerance: float, axis: str, base_size: float) -> float | None:
        """The size along ``axis`` where ``error`` reaches ``tolerance``, or round to nearest stagnates first; None when
        neither grows along ``axis`` or no base length was supplied."""
        crossings = [self.error.crossing(tolerance, axis, base_size)]
        if self.swamping is not None:
            crossings.append(self.swamping.crossing(1.0, axis, base_size))
        found = [size for size in crossings if size is not None]
        return min(found) if found else None


def accumulation_errors(d, fmt: Format, rounding: Rounding | str,
                        base_lengths: Mapping[tuple[str, str], int] | None = None) -> tuple[AccumulationError, ...]:
    """Every declared sum of the derivation ``d``'s graph accumulated in ``fmt``; ``base_lengths``: (op output, sum's
    ``what``) -> its number of terms at the base sizes."""
    rounding = Rounding(rounding)
    base_lengths = base_lengths or {}
    return tuple(_error(op.output.name, s, fmt, rounding, base_lengths.get((op.output.name, s.what)))
                 for op in d.graph.ops for s in of(op).accumulations(op, d))


def _error(op: str, s: Accumulation, fmt: Format, rounding: Rounding, base: int | None) -> AccumulationError:
    k, gain = s.length, s.gain
    if not ((k / 2).le(gain) and gain.le(k)):
        raise ValueError(f"{op} {s.what}: gain {gain} outside [K/2, K] for K = {k}: not covered by the partial-sum law")
    u = float(fmt.unit_roundoff)
    nearest = rounding == Rounding.NEAREST
    worst_u = u if nearest else 2 * u
    error = Quantity(k / 2, None if base is None else u * math.sqrt((base + 1) / 2))
    worst = Quantity(k, None if base is None else worst_u * base)
    stated = (EQUICORRELATED_PARTIAL_SUMS,) + ((MEAN_INDEPENDENT_ROUNDING,) if nearest else ())
    swamping = Quantity(gain, _swamping_base(gain, k, base, u)) if nearest else None
    return AccumulationError(op, s, fmt, rounding, error, worst, swamping, stated)


def _swamping_base(gain: Scale, k: Mono, base: int | None, u: float) -> float | None:
    """u K0^rho for a gain rho K (rho exact from the exponents); None for a fixed-size sum, a piecewise gain or no
    base."""
    if base is None or not k.powers or not isinstance(gain, Mono):
        return None
    axis, power = k.powers[0]
    rho = Fraction(gain.get(axis)) / power
    return u * base ** float(rho) if gain == k * rho else None
