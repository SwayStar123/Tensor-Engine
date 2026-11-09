"""`intervals`: each outward-rounded bound holds the exact value (mpmath, 120 digits) at points spanning tiny, unit,
large and near-overflow arguments, and the arithmetic encloses every product of its ends' signs."""
from decimal import Decimal
from fractions import Fraction

import mpmath as mp
import pytest

from tensor_engine.intervals import INF, I, exp, exp_bounds, expm1_bounds, ln_bounds, neg_log1m_bounds

POINTS = ["0", "1e-300", "3e-21", "1e-20", "2.5e-9", "0.1", "0.5", "1", "7.25", "709.78271289338397", "1427.79", "1e5"]


def _holds(bounds: I, exact) -> bool:
    with mp.workdps(120):
        return mp.mpf(str(bounds.lo)) <= exact <= mp.mpf(str(bounds.hi))


@pytest.mark.parametrize("x", POINTS)
def test_exp_and_expm1_bound_the_exact_value(x):
    with mp.workdps(120):
        assert _holds(exp_bounds(Decimal(x)), mp.exp(mp.mpf(x)))
        assert _holds(exp_bounds(-Decimal(x)), mp.exp(-mp.mpf(x)))
        assert _holds(expm1_bounds(Decimal(x)), mp.expm1(mp.mpf(x)))


@pytest.mark.parametrize("x", POINTS[1:])
def test_ln_bounds_the_exact_value(x):
    with mp.workdps(120):
        assert _holds(ln_bounds(Decimal(x)), mp.log(mp.mpf(x)))


@pytest.mark.parametrize("q", ["0", "1e-300", "3e-21", "1e-20", "0.25", "0.9999999999999999444888487687421729788184"])
def test_neg_log1m_bounds_the_exact_value(q):
    with mp.workdps(120):
        assert _holds(neg_log1m_bounds(Decimal(q)), -mp.log1p(-mp.mpf(q)))


def test_neg_log1m_is_infinite_from_one():
    assert neg_log1m_bounds(Decimal(1)) == I(INF, INF)


@pytest.mark.parametrize("a, b", [((-2, 3), (5, 7)), ((-2, -1), (-3, 4)), ((0, 1), (0, INF)), ((1, 3), (-7, -5))])
def test_products_and_sums_enclose_every_end(a, b):
    x, y = I(Decimal(a[0]), Decimal(a[1])), I(Decimal(b[0]), Decimal(b[1]))
    product, total = x * y, x + y
    for p in a:
        for r in b:
            value = Decimal(0) if p == 0 or r == 0 else Decimal(p) * Decimal(r)
            assert product.lo <= value <= product.hi
            assert total.lo <= Decimal(p) + Decimal(r) <= total.hi


def test_an_inexact_fraction_is_enclosed_strictly():
    third = I.of(Fraction(1, 3))
    assert third.lo < third.hi and Fraction(third.lo) < Fraction(1, 3) < Fraction(third.hi)
    assert exp(I.of(0.0)) == I(Decimal(1), Decimal(1))
