"""Scalar normalization at numeric domain boundaries."""

from fractions import Fraction
from math import isfinite
from numbers import Integral, Rational, Real
from operator import index


def _temporal(value) -> bool:
    return getattr(getattr(value, "dtype", None), "kind", None) in ("m", "M")


def integer_count(value, *, minimum: int) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or _temporal(value):
        raise TypeError("expected a non-temporal integer count")
    count = index(value)
    if count < minimum:
        raise ValueError(f"expected an integer count of at least {minimum}")
    return count


def full_rank_rms_width(rows, cols) -> float:
    try:
        return float(max(integer_count(rows, minimum=1), integer_count(cols, minimum=1)))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("full-rank RMS requires positive integer rows and cols within float range") from exc


def finite_real(value) -> Real:
    if not isinstance(value, Real) or _temporal(value):
        raise TypeError("expected a real scalar")
    # Use Python integers so fixed-width scalar powers cannot wrap.
    if isinstance(value, Integral):
        value = index(value)
    if not isfinite(value):
        raise ValueError("expected a finite real scalar")
    return value


def exact_ratio(value) -> Fraction:
    if isinstance(value, Rational):
        return Fraction(value)
    return Fraction(*value.as_integer_ratio())


def matches_ratio(value, expected: Rational) -> bool:
    """Exact identity of a represented scalar, not of its unrounded source expression."""
    if hasattr(value, "new_tensor"):  # Scalar tensors compare a real setting at their own floating precision.
        if value.is_floating_point():
            expected = exact_ratio(value.new_tensor(float(expected)).item())
        value = value.item()
    return (value is not None and (isinstance(value, Rational) or isfinite(value))
            and exact_ratio(value) == expected)
