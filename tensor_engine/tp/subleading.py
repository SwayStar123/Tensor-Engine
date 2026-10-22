"""Finite-width predictions from the terms retained by a TP width series."""
from __future__ import annotations

from fractions import Fraction

from .series import Series


class SubleadingUndefined(ValueError):
    """The requested CLT-order correction is not represented by the program."""


def finite_width_rms(series: Series, widths, *, corrected: bool = True) -> tuple[float, ...]:
    """Predict RMS at width ratios ``widths``, optionally through the first CLT-order correction.

    The calculator propagates a correlated width series.  This operation evaluates its leading term
    plus the term half a width power below it; it never invents a missing covariance correction.
    """
    if series.is_zero:
        raise SubleadingUndefined("zero series has no leading finite-width term")
    lead = series.lead
    if corrected:
        correction = lead - Fraction(1, 2)
        if correction not in series.terms:
            raise SubleadingUndefined(
                f"series has no n^-1/2 correction below leading order n^{lead}"
            )
        prediction = Series({lead: series.terms[lead], correction: series.terms[correction]})
    else:
        prediction = series.leading()
    return tuple(prediction.value_rms(width) for width in widths)


def transient_weight(series: Series) -> float:
    """RMS coefficient of the first CLT correction."""
    if series.is_zero:
        raise SubleadingUndefined("zero series has no leading finite-width term")
    correction = series.lead - Fraction(1, 2)
    if correction not in series.terms:
        raise SubleadingUndefined(
            f"series has no n^-1/2 correction below leading order n^{series.lead}"
        )
    return series.rms()[correction]
