"""Exact mirror of formal/TensorEngine/Proofs/LearningRateTransfer/Instance/Window/Check/{Dyadic,Elementary}.lean.

An Ival (lo, hi) at precision p is [lo·2^-p, hi·2^-p]; the public precision is P, the transcendental enclosures work
at W. `tests/test_lean_differential_order_one.py` checks that Lean `#eval` returns the same integers.
"""
from fractions import Fraction
from typing import NamedTuple

P = 64
W = 128
ERF_SPLIT = 3 << P  # series below, continued fraction at or above
CF_DEPTH = 30
TAYLOR_FUEL = 100
TAYLOR_EPS = 1 << (W - P - 10)
SQRT_FUEL = 64


class Ival(NamedTuple):
    lo: int
    hi: int


def cdiv(a: int, b: int) -> int:
    return -((-a) // b)


def ce(p: int, n: int) -> int:
    return -((-n) >> p)


def cdiv_n(a: int, b: int) -> int:
    """`ceDivN` (a, b ≥ 0; b = 0 gives 0 as in Lean)."""
    return (a + max(b - 1, 0)) // b if b else 0


def ce_shift_n(q: int, a: int) -> int:
    return (a + ((1 << q) - 1)) >> q


def of_int_at(p: int, n: int) -> Ival:
    return Ival(n << p, n << p)


def of_int(n: int) -> Ival:
    return of_int_at(P, n)


def of_rat(a: Fraction, b: Fraction) -> Ival:
    return Ival((a.numerator << P) // a.denominator, cdiv(b.numerator << P, b.denominator))


def rat(q: Fraction) -> Ival:
    return of_rat(q, q)


ZERO = Ival(0, 0)
ONE = of_int(1)


def add(i: Ival, j: Ival) -> Ival:
    return Ival(i.lo + j.lo, i.hi + j.hi)


def neg(i: Ival) -> Ival:
    return Ival(-i.hi, -i.lo)


def sub(i: Ival, j: Ival) -> Ival:
    return Ival(i.lo - j.hi, i.hi - j.lo)


def mul_nat(i: Ival, n: int) -> Ival:
    return Ival(i.lo * n, i.hi * n)


def div_nat(i: Ival, n: int) -> Ival:
    return Ival(i.lo // n, cdiv(i.hi, n))


def mul_at(p: int, i: Ival, j: Ival) -> Ival:
    """The extreme corner products (Lean picks the same corners by the endpoint signs)."""
    c = (i.lo * j.lo, i.lo * j.hi, i.hi * j.lo, i.hi * j.hi)
    return Ival(min(c) >> p, ce(p, max(c)))


def sq_at(p: int, i: Ival) -> Ival:
    if 0 <= i.lo:
        return Ival((i.lo * i.lo) >> p, ce(p, i.hi * i.hi))
    if i.hi <= 0:
        return Ival((i.hi * i.hi) >> p, ce(p, i.lo * i.lo))
    return Ival(0, ce(p, max(i.lo * i.lo, i.hi * i.hi)))


def inv_pos(p: int, i: Ival) -> Ival:
    n = 1 << (2 * p)
    return Ival(n // i.hi, cdiv(n, i.lo))


def inv_ok(i: Ival) -> bool:
    return 0 < i.lo or i.hi < 0


def inv_at(p: int, i: Ival) -> Ival:
    if 0 < i.lo:
        return inv_pos(p, i)
    if i.hi < 0:
        return neg(inv_pos(p, neg(i)))
    return Ival(0, 0)


def bit_len(n: int) -> int:
    a = 0 if n >> 256 == 0 else 256
    for k in (128, 64, 32, 16, 8):
        a = a if n >> (a + k) == 0 else a + k
    return a + 8


def isqrt(n: int) -> int:
    r = 1 << ((bit_len(n) + 1) // 2)
    for _ in range(SQRT_FUEL):
        r2 = (r + (n // r if r else 0)) // 2
        if r2 >= r:
            break
        r = r2
    return r


def isqrt_lo(n: int) -> int:
    r = isqrt(n)
    return r if r * r <= n else 0


def isqrt_hi(n: int) -> int:
    r = isqrt(n)
    if n <= r * r:
        return r
    if n <= (r + 1) * (r + 1):
        return r + 1
    return n + 1


def sqrt_at(p: int, i: Ival) -> Ival:
    return Ival(0 if i.lo <= 0 else isqrt_lo(i.lo << p), isqrt_hi(max(i.hi, 0) << p))


def round_down(q: int, i: Ival) -> Ival:
    return Ival(i.lo >> q, ce(q, i.hi))


def mul(i: Ival, j: Ival) -> Ival:
    return mul_at(P, i, j)


def sq(i: Ival) -> Ival:
    return sq_at(P, i)


def inv(i: Ival) -> Ival:
    return inv_at(P, i)


def sqrt(i: Ival) -> Ival:
    return sqrt_at(P, i)


PI = of_rat(Fraction(314159265358979323846, 10 ** 20), Fraction(314159265358979323847, 10 ** 20))


def pos(i: Ival) -> bool:
    return 0 < i.lo


def hi_lt(i: Ival, c: Fraction) -> bool:
    return i.hi * c.denominator < c.numerator << P


def lo_gt(i: Ival, c: Fraction) -> bool:
    return c.numerator << P < i.lo * c.denominator


def subset(i: Ival, j: Ival) -> bool:
    return j.lo <= i.lo and i.hi <= j.hi


def mag(i: Ival) -> int:
    return max(abs(i.lo), abs(i.hi))


def lean_rat(q: Fraction) -> str:
    return f"({q.numerator} / {q.denominator} : ℚ)" if q.denominator != 1 else f"({q.numerator} : ℚ)"


def lean_ival(i: Ival) -> str:
    return f"⟨{i.lo}, {i.hi}⟩"


# --- Elementary.lean ---

def log2(n: int) -> int:
    return max(n.bit_length() - 1, 0)


def exp_pt(a: int, p: int) -> Ival:
    """exp(a·2^-p) at W: degree-6 Taylor at y = a·2^-(p+s) ± remainder, in ℕ, squared s times."""
    m = abs(a)
    s = log2(m >> p) + 13
    e = p + s
    ev = (720 << 6 * e) + (360 * m ** 2 << 4 * e) + (30 * m ** 4 << 2 * e) + m ** 6
    od = (720 * m << 5 * e) + (120 * m ** 3 << 3 * e) + (6 * m ** 5 << e)
    n = (ev + od if a >= 0 else max(ev - od, 0)) << W
    d = 720 << (6 * e)
    r = cdiv_n(m ** 7 * 8 << W, 35280 << (7 * e))
    lo, hi = max(n // d - r, 0), cdiv_n(n, d) + r
    for _ in range(s):
        lo, hi = (lo * lo) >> W, ce_shift_n(W, hi * hi)
    return Ival(lo, hi)


def exp_w(p: int, i: Ival) -> Ival:
    if i.lo >= i.hi:
        return exp_pt(i.lo, p)
    return Ival(exp_pt(i.lo, p).lo, exp_pt(i.hi, p).hi)


def exp(i: Ival) -> Ival:
    return round_down(W - P, exp_w(P, i))


def tanh(i: Ival) -> Ival:
    one = of_int_at(W, 1)
    e = exp_w(P, Ival(-2 * i.hi, -2 * i.lo))
    return round_down(W - P, sub(mul_nat(inv_at(W, add(one, e)), 2), one))


TWO_DIV_SQRT_PI = Ival(383967533763538142976709002171614043722, 383967533763538142977320105481466756863)
ERF_C = round_down(W - P, TWO_DIV_SQRT_PI)


def taylor_state(a: int) -> tuple[int, int, int, int, int, int, int]:
    t2, x = a * a, a << (W - P)
    k, xl, xh, pl, ph, ql, qh = 0, x, x, 0, 0, 0, 0
    for _ in range(TAYLOR_FUEL):
        if cdiv_n(xh, 2 * k + 1) <= TAYLOR_EPS:
            break
        xl1 = ((xl * t2) >> W) // (k + 1)
        xh1 = cdiv_n(ce_shift_n(W, xh * t2), k + 1)
        pl, ph = pl + xl // (2 * k + 1), ph + cdiv_n(xh, 2 * k + 1)
        ql, qh = ql + xl1 // (2 * k + 3), qh + cdiv_n(xh1, 2 * k + 3)
        xl, xh = ((xl1 * t2) >> W) // (k + 2), cdiv_n(ce_shift_n(W, xh1 * t2), k + 2)
        k += 2
    return k, xl, xh, pl, ph, ql, qh


def erf_taylor(a: int) -> Ival:
    k, _, xh, pl, ph, ql, qh = taylor_state(a)
    t = Ival(pl - qh, ph - ql)
    return Ival(mul_at(W, TWO_DIV_SQRT_PI, t).lo,
                mul_at(W, TWO_DIV_SQRT_PI, add(t, Ival(0, cdiv_n(xh, 2 * k + 1)))).hi)


def cf_state(a: int) -> tuple[int, int]:
    t, one2 = a << (W - P), 1 << (2 * W)
    rl, rh = 0, (CF_DEPTH + 1) * cdiv_n(one2, 2 * t)
    for k in reversed(range(CF_DEPTH)):
        rl, rh = (k + 1) * (one2 // (2 * (t + rh))), (k + 1) * cdiv_n(one2, 2 * (t + rl))
    return rl, rh


def erf_cf(a: int) -> Ival:
    t, one2 = a << (W - P), 1 << (2 * W)
    rl, rh = cf_state(a)
    k = Ival(one2 // (t + rh), cdiv_n(one2, t + rl))
    e = exp_pt(-(a * a), 2 * P)
    return sub(of_int_at(W, 1), div_nat(mul_at(W, mul_at(W, TWO_DIV_SQRT_PI, e), k), 2))


def erf_pos(a: int) -> Ival:
    return erf_taylor(a) if a < ERF_SPLIT else erf_cf(a)


def erf_pt(a: int) -> Ival:
    return erf_pos(a) if 0 <= a else neg(erf_pos(-a))


def erf(i: Ival) -> Ival:
    return round_down(W - P, Ival(erf_pt(i.lo).lo, erf_pt(i.hi).hi))
