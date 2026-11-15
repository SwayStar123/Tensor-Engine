"""Outward-certified F and Student t upper quantiles for the release gates (coord's lack-of-fit tests, verdicts' t
cuts): the F tail is the regularised incomplete beta at half-integer parameters, enclosed in `mpmath.iv` by its finite
recurrences from closed-form base cases; scipy only proposes the point that the enclosure certifies."""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from functools import cache

from mpmath import iv, libmp
from scipy import stats

PREC = 160      # bits: the recurrences lose at most a few per step against the tail's size (tested to df 20000)
PAD = Fraction(1, 2 ** 40)    # the first step above scipy's quantile, relative; doubled until the tail is certified


@contextmanager
def iv_precision(bits=PREC):
    """`iv` at ``bits``, restored after."""
    old = iv.prec
    iv.prec = bits
    try:
        yield
    finally:
        iv.prec = old


def _iv(q):
    """The exact Fraction ``q`` as an `iv` interval."""
    return iv.mpf(q.numerator) / q.denominator


def _base(x, y, a, b):
    """(I_x(a, b), B(a, b)) for a, b ∈ {½, 1}: I_x(½, ½) = (2/π) asin √x (as atan2(√x, √y), y = 1 − x),
    I_x(½, 1) = √x, I_x(1, ½) = 1 − √y, I_x(1, 1) = x."""
    if a == b == Fraction(1, 2):
        return 2 * iv.atan2(iv.sqrt(x), iv.sqrt(y)) / iv.pi, iv.pi
    if a == Fraction(1, 2):
        return iv.sqrt(x), iv.mpf(2)
    return (1 - iv.sqrt(y), iv.mpf(2)) if b == Fraction(1, 2) else (x, iv.mpf(1))


def beta_tail(x, a2, b2):
    """An `iv` enclosure of I_x(a2/2, b2/2) (``x`` an exact Fraction in (0, 1), a2, b2 positive integers): `_base`
    stepped up by I_x(a + 1, b) = I_x(a, b) − t / a and I_x(a, b + 1) = I_x(a, b) + t / b,
    t = x^a (1 − x)^b / B(a, b)."""
    with iv_precision():
        x = _iv(x)
        y = 1 - x
        a, b = Fraction(2 - a2 % 2, 2), Fraction(2 - b2 % 2, 2)
        value, beta = _base(x, y, a, b)
        term = (iv.sqrt(x) if a.denominator == 2 else x) * (iv.sqrt(y) if b.denominator == 2 else y) / beta
        while 2 * a < a2:
            value -= term / _iv(a)
            term *= x * _iv(a + b) / _iv(a)
            a += 1
        while 2 * b < b2:
            value += term / _iv(b)
            term *= y * _iv(a + b) / _iv(b)
            b += 1
        return value


def _upper(interval):
    """An `iv` interval's upper end as a Fraction."""
    return Fraction(*libmp.to_rational(interval._mpi_[1]))


def f_tail_upper(t, d1, d2):
    """An upper bound (a Fraction) on P(F(d1, d2) > t): I_{d2/(d2 + d1 t)}(d2/2, d1/2)."""
    return _upper(beta_tail(Fraction(d2) / (d2 + d1 * t), d2, d1))


@cache
def f_isf(level, d1, d2):
    """A Fraction t ≥ F(d1, d2)'s upper ``level`` quantile, certified: P(F > t) ≤ ``level`` (the float, exactly)."""
    guess, pad = Fraction(float(stats.f.isf(level, d1, d2))), PAD
    while f_tail_upper(guess * (1 + pad), d1, d2) > Fraction(level):
        pad *= 2
    return guess * (1 + pad)


@cache
def t_isf(level, df):
    """An upper bound (a Fraction) on Student t(df)'s upper ``level`` quantile (``level`` < ½): √ of F(1, df)'s at
    2 ``level``, rounded up."""
    with iv_precision():
        return _upper(iv.sqrt(_iv(f_isf(2 * level, 1, df))))
