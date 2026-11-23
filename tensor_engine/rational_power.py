"""x y^g for positive rationals x, y and a rational g, compared with 1 rigorously: equality exactly (`equals_one`), else
by ball arithmetic in private Decimal contexts at doubling precision (`at_most_one`). Centres are correctly rounded
(Decimal's add, multiply, divide, ln, exp) and charged 10 half-ulps; radii are rounded up. The log of a rational within
1/4 of 1 is a series in (x - 1) / (x + 1), so a near-unit ratio keeps its digits."""
from dataclasses import dataclass
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from fractions import Fraction

START, CAP = 40, 3000           # digits: the first precision, doubled while at most CAP (the last tried: 2560)
EXACT_BITS = 4096               # equality is decided exactly only for operands (numerators, denominators) this small
WIDTH = Decimal("5e-16")        # the log's radius at which the value is returned: relative width below 1e-15
FLOAT_FLOOR = Decimal(-746)     # a log below it is a value that underflows float: 0.0
UP = Context(prec=30, rounding=ROUND_CEILING, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])    # radii, rounded up
DOWN = Context(prec=30, rounding=ROUND_FLOOR, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])     # lower ends, rounded down


def _root(n: int, k: int) -> int | None:
    """The integer k-th root of n >= 1 if n is a k-th power, else None."""
    if n == 1 or k == 1:
        return n
    if k >= n.bit_length():         # 2^k > n
        return None
    r = 1 << -(-n.bit_length() // k)
    while (s := ((k - 1) * r + n // r ** (k - 1)) // k) < r:
        r = s
    return r if r ** k == n else None


def equals_one(x: Fraction, y: Fraction, g: Fraction) -> bool:
    """x y^g == 1 exactly (x, y > 0). With g = p / q in lowest terms x^q y^p = 1 forces q | v_l(y) at every prime l,
    so y = b^q and x = b^-p; the root and a bit-length bound keep the cost within the inputs' sizes, which
    `at_most_one` caps at EXACT_BITS."""
    p, q = g.numerator, g.denominator
    num, den = _root(y.numerator, q), _root(y.denominator, q)
    if num is None or den is None:
        return False
    if num == den:
        return x == 1
    if abs(p) * (num.bit_length() + den.bit_length() - 2) > x.numerator.bit_length() + x.denominator.bit_length():
        return False
    return x == Fraction(num, den) ** -p


@dataclass(frozen=True)
class _Ball:
    c: Decimal      # centre
    r: Decimal      # radius: the exact value lies in [c - r, c + r]


class _Arithmetic:
    """Ball operations at ``digits``: each centre rounded once (correctly rounded: at most half an ulp; 10 half-ulps
    are charged), each radius rounded up."""

    def __init__(self, digits: int):
        self.ctx = Context(prec=digits, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[])
        self.ulps = Decimal(f"5e{1 - digits}")
        self.truncation = Decimal(f"1e{1 - 9 * digits // 10}")     # >= 2^(2 - 3 digits): a top-bits integer's error
        self.ln2 = self._rounded(self.ctx.ln(Decimal(2)), Decimal(0))

    def _rounded(self, c: Decimal, r: Decimal) -> _Ball:
        return _Ball(c, UP.add(r, UP.multiply(UP.abs(c), self.ulps)))

    def integer(self, n: int) -> _Ball:
        """n >= 0; past 3 x digits bits, its top bits times 2^k (relative truncation below 2^(1 - 3 digits))."""
        k = max(n.bit_length() - 3 * self.ctx.prec, 0)
        if not k:
            return _Ball(Decimal(n), Decimal(0))
        scale = self.exp(self.mul(_Ball(Decimal(k), Decimal(0)), self.ln2))
        top = self.mul(_Ball(Decimal(n >> k), Decimal(0)), scale)
        return _Ball(top.c, UP.add(top.r, UP.multiply(UP.abs(top.c), self.truncation)))

    def rational(self, x: Fraction) -> _Ball:
        b = self.div(self.integer(abs(x.numerator)), self.integer(x.denominator))
        return _Ball(self.ctx.copy_negate(b.c) if x < 0 else b.c, b.r)

    def add(self, a: _Ball, b: _Ball) -> _Ball:
        return self._rounded(self.ctx.add(a.c, b.c), UP.add(a.r, b.r))

    def mul(self, a: _Ball, b: _Ball) -> _Ball:
        r = UP.add(UP.add(UP.multiply(UP.abs(a.c), b.r), UP.multiply(UP.abs(b.c), a.r)), UP.multiply(a.r, b.r))
        return self._rounded(self.ctx.multiply(a.c, b.c), r)

    def div(self, a: _Ball, b: _Ball) -> _Ball:
        """b's ball excludes 0: |a/b - a.c/b.c| <= (|a.c| b.r + |b.c| a.r) / (|b.c| (|b.c| - b.r))."""
        low = DOWN.subtract(self.ctx.copy_abs(b.c), b.r)
        if low <= 0:
            raise ValueError("division by a ball holding 0")
        r = UP.divide(UP.add(UP.multiply(UP.abs(a.c), b.r), UP.multiply(UP.abs(b.c), a.r)),
                      DOWN.multiply(self.ctx.copy_abs(b.c), low))
        return self._rounded(self.ctx.divide(a.c, b.c), r)

    def exp(self, a: _Ball) -> _Ball:
        """|e^x - e^a.c| <= e^a.c (e^a.r - 1) <= e^a.c (a.r + a.r^2) for a.r <= 1 (infinite past it), in UP
        arithmetic (Decimal's exp rounds half-even in any context, so it does not bound the radius)."""
        c = self.ctx.exp(a.c)
        growth = UP.add(a.r, UP.multiply(a.r, a.r)) if a.r <= 1 else Decimal("Infinity")
        return self._rounded(c, UP.multiply(UP.abs(c), growth))

    def ln(self, x: Fraction) -> _Ball:
        """ln x (x > 0): within 1/4 of 1, 2 atanh((x - 1) / (x + 1)) summed until a term is below an ulp of the sum,
        its tail (geometric, ratio z^2 <= 1/49) bounded by twice the last term; else ln of its integer parts."""
        if x == 1:
            return _Ball(Decimal(0), Decimal(0))
        if abs(x - 1) <= Fraction(1, 4):
            z = self.rational((x - 1) / (x + 1))
            z2, term, total, j = self.mul(z, z), z, z, 1
            while UP.add(UP.abs(term.c), term.r) > UP.multiply(UP.abs(total.c), self.ulps):
                term = self.mul(term, z2)
                total = self.add(total, self.div(term, _Ball(Decimal(2 * j + 1), Decimal(0))))
                j += 1
            total = _Ball(total.c, UP.add(total.r, UP.multiply(UP.add(UP.abs(term.c), term.r), 2)))
            return self.mul(_Ball(Decimal(2), Decimal(0)), total)
        return self.sub(self._ln_integer(x.numerator), self._ln_integer(x.denominator))

    def sub(self, a: _Ball, b: _Ball) -> _Ball:
        return self.add(a, _Ball(self.ctx.copy_negate(b.c), b.r))

    def _ln_integer(self, n: int) -> _Ball:
        """ln n = ln(n >> k) + k ln 2 + ln(1 + d), 0 <= d < 2^(1 - 3 digits), for n >= 1."""
        k = max(n.bit_length() - 3 * self.ctx.prec, 0)
        head = self._rounded(self.ctx.ln(Decimal(n >> k)), Decimal(0))
        whole = self.add(head, self.mul(_Ball(Decimal(k), Decimal(0)), self.ln2))
        return _Ball(whole.c, UP.add(whole.r, self.truncation))


def at_most_one(x: Fraction, y: Fraction, g: Fraction) -> float | None:
    """x y^g as a float if it is at most 1, None if above (x, y > 0): 1.0 where equality is decided exactly (operands
    within EXACT_BITS), else once the log's ball excludes 0 and is narrower than WIDTH (or below FLOAT_FLOOR), at
    doubling precision; ValueError past CAP digits (an exact 1 with larger operands is refused so, never guessed)."""
    operands = (x.numerator, x.denominator, y.numerator, y.denominator, g.numerator, g.denominator)
    if max(abs(n).bit_length() for n in operands) <= EXACT_BITS and equals_one(x, y, g):
        return 1.0
    digits = START
    while digits <= CAP:
        a = _Arithmetic(digits)
        log = a.add(a.ln(x), a.mul(a.rational(g), a.ln(y)))
        if DOWN.subtract(log.c, log.r) > 0:
            return None
        high = UP.add(log.c, log.r)
        if high < FLOAT_FLOOR:
            return 0.0
        if high < 0 and log.r <= WIDTH:
            return float(a.ctx.exp(log.c))
        digits *= 2
    raise ValueError(f"x y^g against 1 is undecided at precision {digits // 2} digits")
