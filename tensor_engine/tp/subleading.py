"""Truncations of TP width series."""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from ..errors import LimitRefusal
from .series import UNDETERMINED, Origin, Series, Term


class SubleadingUndefined(LimitRefusal):
    """The requested CLT-order correction is not represented by the program."""


@dataclass(frozen=True)
class RmsTruncation:
    values: tuple[float, ...]
    retained_orders: tuple[Fraction, ...]
    next_represented_omitted_order: Fraction | None


def _leading(series: Series) -> Fraction:
    if series.undetermined:
        raise SubleadingUndefined(f"series {UNDETERMINED}")
    if series.is_zero:
        raise SubleadingUndefined("zero series has no leading finite-width term")
    return series.lead


def _clt_correction(series: Series) -> tuple[Fraction, Term]:
    exponent = _leading(series) - Fraction(1, 2)
    if series.floor is not None and exponent <= series.floor.order:
        raise SubleadingUndefined(f"n^{exponent} is at or below the orders pruned at n^{series.floor.order}: undetermined")
    term = series.terms.get(exponent)
    if term is None:
        raise SubleadingUndefined(f"series has no n^-1/2 correction below leading order n^{series.lead}")
    if term.origin is not Origin.CLT:
        raise SubleadingUndefined(f"term at n^{exponent} has {term.origin.value} origin, not CLT fluctuation origin")
    return exponent, term


def rms_truncation(series: Series, width_ratios, *, include_clt: bool = True) -> RmsTruncation:
    """Evaluate the represented prefix through the first relative CLT order."""
    ratios = tuple(width_ratios)
    for ratio in ratios:
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"width ratio must be finite and positive, got {ratio!r}")
    retained = [_leading(series)]
    if include_clt:
        correction, _ = _clt_correction(series)
        retained = sorted((exponent for exponent in series.terms if exponent >= correction), reverse=True)
    truncated = Series({exponent: series.terms[exponent] for exponent in retained}, series.floor)
    floor = series.floor.order if series.floor else None      # an order at or below it is incomplete, not represented
    omitted = [e for e in series.terms if e not in retained and (floor is None or e > floor)]
    return RmsTruncation(
        tuple(truncated.value_rms(ratio) for ratio in ratios),
        tuple(retained),
        max(omitted) if omitted else None,
    )


def clt_coefficient_rms(series: Series) -> float:
    """Return the represented first CLT correction's RMS coefficient."""
    exponent, _ = _clt_correction(series)
    return series.rms()[exponent]
