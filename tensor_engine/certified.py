"""Certified rounding of positive reals given by their logs. `rounded` returns the float e^log rounds to (half-even),
`power` that of x^g, `at_most_one` decides x y^g against 1 and rounds it, `equals_one` decides x y^g = 1 exactly. A log
is an interval in private Decimal contexts at doubling precision: +, -, x, / rounded outward, ln and exp (correctly
rounded half-even) widened by one step, a rational past 3 x digits bits by its top bits. A float is returned only once
both ends of the value's interval round to it (opposite signed zeros and infinities disagree), or to adjacent floats
whose midpoint is decided exactly to be the value; past CAP digits the value is refused as undecided, never guessed."""
import math
from collections.abc import Callable
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

START, CAP = 40, 3000           # digits: the first precision, doubled while at most CAP (the last tried: 2560)
ROOT_BUDGET = 1 << 22           # the largest root order times operand bits `equals_one` takes a root at
ZERO = Decimal(0)

Interval = tuple[Decimal, Decimal]


def _bits(x: Fraction) -> int:
    return max(x.numerator.bit_length(), x.denominator.bit_length())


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


def _is_power(z: Fraction, b: Fraction, k: int) -> bool:
    """z == b^k (k >= 1); a bit-length bound rejects a power larger than z before computing it."""
    size = b.numerator.bit_length() + b.denominator.bit_length() - 2
    return size * k <= z.numerator.bit_length() + z.denominator.bit_length() and z == b ** k


def equals_one(x: Fraction, y: Fraction, g: Fraction) -> bool | None:
    """x y^g == 1 exactly (x, y > 0). With g = p / q in lowest terms x^q y^p = 1 forces y = b^q and x = b^-p for a
    rational b (q | v_l(y) at every prime l); b is the root of the cheaper side (root order times operand bits: y's
    q-th, or the |p|-th of 1/x for p > 0, of x for p < 0), the other side checked as its power; None where that root
    costs more than ROOT_BUDGET."""
    p, q = g.numerator, g.denominator
    if p == 0:
        return x == 1
    (z, k), (w, j) = sorted(((y, q), (1 / x if p > 0 else x, abs(p))), key=lambda side: side[1] * _bits(side[0]))
    if 1 < k < _bits(z) and k * _bits(z) > ROOT_BUDGET:
        return None
    num, den = _root(z.numerator, k), _root(z.denominator, k)
    return num is not None and den is not None and _is_power(w, Fraction(num, den), j)


class Arithmetic:
    """Interval operations at ``digits``."""

    def __init__(self, digits: int):
        self.digits = digits
        options = dict(prec=digits, Emax=MAX_EMAX, Emin=MIN_EMIN, traps=[], flags=[])
        self.near = Context(rounding=ROUND_HALF_EVEN, **options)
        self.down = Context(rounding=ROUND_FLOOR, **options)
        self.up = Context(rounding=ROUND_CEILING, **options)
        self.ln2 = self._ln((Decimal(2), Decimal(2)))

    def _ln(self, v: Interval) -> Interval:
        return self.near.next_minus(self.near.ln(v[0])), self.near.next_plus(self.near.ln(v[1]))

    def exp(self, v: Interval) -> Interval:
        return max(self.near.next_minus(self.near.exp(v[0])), ZERO), self.near.next_plus(self.near.exp(v[1]))

    def add(self, u: Interval, v: Interval) -> Interval:
        return self.down.add(u[0], v[0]), self.up.add(u[1], v[1])

    def sub(self, u: Interval, v: Interval) -> Interval:
        return self.down.subtract(u[0], v[1]), self.up.subtract(u[1], v[0])

    def mul(self, u: Interval, v: Interval) -> Interval:
        return (min(self.down.multiply(s, t) for s in u for t in v),
                max(self.up.multiply(s, t) for s in u for t in v))

    def _top(self, n: int) -> tuple[int, int, int]:
        """n's top 3 x digits bits m, whether any were dropped, the shift k: m 2^k <= n < (m + 1) 2^k."""
        k = max(n.bit_length() - 3 * self.digits, 0)
        return n >> k, int(k > 0), k

    def ln(self, x: Fraction) -> Interval:
        """ln x (x > 0): ln of the top bits' quotient plus the shifts' multiple of ln 2."""
        (n, dn, kn), (d, dd, kd) = self._top(x.numerator), self._top(x.denominator)
        quotient = self.down.divide(Decimal(n), Decimal(d + dd)), self.up.divide(Decimal(n + dn), Decimal(d))
        shift = Decimal(kn - kd)
        return self.add(self._ln(quotient), self.mul((shift, shift), self.ln2))

    def value(self, x: Fraction) -> Interval:
        """x itself: exact quotient bounds within 3 x digits bits, else +-e^ln|x|."""
        if x == 0:
            return ZERO, ZERO
        n, d = abs(x.numerator), x.denominator
        v = ((self.down.divide(Decimal(n), Decimal(d)), self.up.divide(Decimal(n), Decimal(d)))
             if max(n.bit_length(), d.bit_length()) <= 3 * self.digits else self.exp(self.ln(Fraction(n, d))))
        return v if x > 0 else (v[1].copy_negate(), v[0].copy_negate())

    def softplus(self, t: Interval) -> Interval:
        """ln(1 + e^t), increasing in t: each end in its direction."""
        return self._softplus(t[0], self.down, self.near.next_minus), self._softplus(t[1], self.up, self.near.next_plus)

    def _softplus(self, t: Decimal, ctx: Context, step) -> Decimal:
        """ln(1 + e^-|t|), plus t where t > 0, each operation rounded by ``ctx`` or widened by ``step``."""
        tail = step(self.near.ln(ctx.add(Decimal(1), max(step(self.near.exp(t.copy_abs().copy_negate())), ZERO))))
        return ctx.add(t, tail) if t > 0 else tail


def _precisions():
    digits = START
    while digits <= CAP:
        yield Arithmetic(digits)
        digits *= 2
    raise ValueError(f"undecided at precision {digits // 2} digits")


def _same(below: float, above: float) -> bool:
    return below == above and math.isfinite(below) and math.copysign(1, below) == math.copysign(1, above)


def rounded(log: Callable[[Arithmetic], Interval],
            is_exactly: Callable[[Fraction], bool | None] | None = None) -> float:
    """The float e^log rounds to: once both ends of its interval round to one float, or to adjacent floats (inf above
    the largest) whose midpoint ``is_exactly`` decides is the value (then half-even); ValueError where it rounds past
    the float range or stays undecided at CAP digits."""
    for a in _precisions():
        low, high = a.exp(log(a))
        below, above = float(low), float(high)
        if below == math.inf:
            raise ValueError("the value exceeds the float range")
        if _same(below, above):
            return below
        if is_exactly is not None and math.nextafter(below, math.inf) == above:
            middle = (Fraction(below) + (Fraction(above) if above < math.inf else Fraction(2) ** 1024)) / 2
            if low <= middle <= high and is_exactly(middle):
                if above == math.inf:       # the overflow threshold rounds half-even to inf
                    raise ValueError("the value exceeds the float range")
                return float(middle)


def power(x: Fraction, g: Fraction) -> float:
    """x^g (x > 0) rounded (`rounded`)."""
    return rounded(lambda a: a.mul(a.value(g), a.ln(x)), lambda m: equals_one(1 / m, x, g))


def at_most_one(x: Fraction, y: Fraction, g: Fraction) -> float | None:
    """x y^g (x, y > 0) rounded if at most 1, None if above: 1.0 where `equals_one` decides it, else once the log's
    interval excludes 0; ValueError where that stays undecided at CAP digits."""
    if equals_one(x, y, g):
        return 1.0

    def log(a: Arithmetic) -> Interval:
        return a.add(a.ln(x), a.mul(a.value(g), a.ln(y)))
    for a in _precisions():
        low, high = log(a)
        if low > 0:
            return None
        if high < 0:
            return rounded(log, lambda m: equals_one(x / m, y, g))
