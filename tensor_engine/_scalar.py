"""Scalar normalization at numeric domain boundaries."""

from fractions import Fraction
from math import isfinite, ulp
from numbers import Integral, Rational, Real
from operator import index
from sys import float_info

import numpy as np

from .errors import DerivationError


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
    if not isinstance(value, Real) and hasattr(value, "item"):
        value = value.item()
    return (value is not None and (isinstance(value, Rational) or isfinite(value))
            and exact_ratio(value) == expected)


def real_literal(value, where, *, table=False):
    """Own arrays before memoization; never coerce a missing or extended-precision entry to a float."""
    if isinstance(value, np.ndarray) and value.dtype.kind in "biufO" and not np.ma.is_masked(value):
        return real_literal(value.tolist(), where, table=table)
    if table and type(value) in (tuple, list):
        return [real_literal(x, where, table=True) for x in value]
    if isinstance(value, np.generic) and type(value) is value.dtype.type and value.dtype.kind in "biuf":
        value = value.item()
    if type(value) is Fraction or type(value) is np.longdouble and np.isfinite(value):
        value = Fraction(*map(index, value.as_integer_ratio()))
    # Encoding domain only: nonzero magnitudes must fit the host argument to Torch.
    if type(value) in (int, bool, Fraction, float) and (value == 0 or ulp(0.) <= abs(value) <= float_info.max):
        return value
    raise DerivationError(f"{where}: expected a finite, representable real literal without masked entries")
