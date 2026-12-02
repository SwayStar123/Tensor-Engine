"""Certified rounding of positive reals given by their logs. `rounded` returns the float e^log rounds to (half-even),
`product` that of prod x^g, `bound` its outward rounding, `sign_of_log` decides it against 1, `product_is_one`
decides exact equality, `exact_power` gives x^g where it is rational, `sign` the sign of a nonzero interval-given
value. A log is an interval in private Decimal contexts at doubling precision: +, -, x, / rounded outward, ln and exp
(correctly rounded half-even) widened by one step, a rational past 3 x digits bits by its top bits, pi by Machin's
formula. A float is returned only once both ends of the value's interval round to it (opposite signed zeros and
infinities disagree), or to adjacent floats whose midpoint is decided exactly to be the value; past CAP digits the
value is refused as undecided, never guessed.

The domain: a product of at most TERMS factors x^g, each x a positive rational of at most OPERAND_BITS bits
(numerator and denominator), each g a rational whose numerator and denominator are at most 2^EXPONENT_BITS, |log2 of
the product| at most SPAN_BITS. In it every query is decided: an exact tie (the product equal to 1, or on a float
midpoint) exactly, over a coprime base of the operands (`product_is_one`), anything else by intervals, whose last
pass carries about 17000 bits; interval amplification (|g| times the operands' log magnitudes) takes at most about
EXPONENT_BITS + 12 + log2 TERMS of them, so a value is resolved once its relative distance to the boundary exceeds
about 2^-16900. That no value off a boundary comes nearer is an assumption, not a proof (published separation bounds
are far weaker than the cap). SPAN_BITS keeps the logs far inside Decimal's range. Outside the domain a query may be
refused as undecided."""
import functools
import math
import sys
from collections.abc import Callable
from decimal import MAX_EMAX, MIN_EMIN, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN, Context, Decimal
from fractions import Fraction

START, CAP = 40, 6000           # digits: the first precision, doubled while at most CAP (the last tried: 5120)
ROOT_BUDGET = 1 << 22           # the most root order times operand bits, or power bits, `exact_power` computes
TERMS, OPERAND_BITS, EXPONENT_BITS, SPAN_BITS = 16, 4096, 16, 4096       # the domain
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


def _no_root(z: Fraction, k: int) -> bool:
    """z is no k-th power: a part above 1 has at most k bits (a k-th power of b >= 2 has more)."""
    return k > 1 and any(n > 1 and k >= n.bit_length() for n in (z.numerator, z.denominator))


def exact_power(x: Fraction, g: Fraction) -> Fraction | None:
    """x^g (x > 0) where it is rational and its root and power cost at most ROOT_BUDGET; None otherwise."""
    p, q = g.numerator, g.denominator
    if _no_root(x, q) or q > 1 and q * _bits(x) > ROOT_BUDGET:
        return None
    num, den = _root(x.numerator, q), _root(x.denominator, q)
    if num is None or den is None or abs(p) * _bits(Fraction(num, den)) > ROOT_BUDGET:
        return None
    return Fraction(num, den) ** p


def _coprime_base(values: list[int]) -> list[int]:
    """Pairwise coprime integers > 1 whose products give every one of ``values`` (gcd refinement, no factoring):
    x and b with g = gcd(x, b) > 1 become g and their parts free of g's powers (`_strip`), which shrinks their product
    by at least g, so it terminates; stripping whole powers keeps a prime power's refinement logarithmic."""
    base, pending = [], [v for v in values if v > 1]
    while pending:
        x = pending.pop()
        for i, b in enumerate(base):
            if (g := math.gcd(x, b)) > 1:
                base.pop(i)
                pending += [n for n in (g, _strip(b, g)[0], _strip(x, g)[0]) if n > 1]
                break
        else:
            base.append(x)
    return base


def _strip(n: int, b: int) -> tuple[int, int]:
    """(n / b^v, v) for v = n's valuation at b > 1: a power of two by shifting (its trailing zero bits), else dividing by
    b^(2^k) at a time (big-integer division is quadratic, so a long run of small divisions is not)."""
    if b & (b - 1) == 0:
        count = ((n & -n).bit_length() - 1) // (b.bit_length() - 1)
        return n >> (count * (b.bit_length() - 1)), count
    count = 0
    while n % b == 0:
        power, k = b, 1
        while n % (power * power) == 0:
            power, k = power * power, 2 * k
        n, count = n // power, count + k
    return n, count


def _valuation(n: int, b: int) -> int:
    return _strip(n, b)[1]


def product_is_one(terms: list[tuple[Fraction, Fraction]]) -> bool:
    """prod x^g == 1 for rationals x > 0 and g, exactly: over a coprime base of the x's numerators and denominators
    (multiplicatively independent), it holds iff every base element's exponent sum_i g_i v_b(x_i) is 0."""
    base = _coprime_base([n for x, _ in terms for n in (x.numerator, x.denominator)])
    return all(sum(g * (_valuation(x.numerator, b) - _valuation(x.denominator, b)) for x, g in terms) == 0
               for b in base)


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

    def log1p(self, v: Interval) -> Interval:
        """ln(1 + v) (v > -1)."""
        return self._ln((self.down.add(Decimal(1), v[0]), self.up.add(Decimal(1), v[1])))

    def sqrt(self, v: Interval) -> Interval:
        return self.near.next_minus(self.near.sqrt(max(v[0], ZERO))), self.near.next_plus(self.near.sqrt(v[1]))

    def add(self, u: Interval, v: Interval) -> Interval:
        return self.down.add(u[0], v[0]), self.up.add(u[1], v[1])

    def sub(self, u: Interval, v: Interval) -> Interval:
        return self.down.subtract(u[0], v[1]), self.up.subtract(u[1], v[0])

    def mul(self, u: Interval, v: Interval) -> Interval:
        return (min(self.down.multiply(s, t) for s in u for t in v),
                max(self.up.multiply(s, t) for s in u for t in v))

    def div(self, u: Interval, v: Interval) -> Interval:
        """u / v (v > 0)."""
        return (min(self.down.divide(s, t) for s in u for t in v),
                max(self.up.divide(s, t) for s in u for t in v))

    def _top(self, n: int) -> tuple[int, int, int]:
        """n's top 3 x digits bits m, whether any were dropped, the shift k: m 2^k <= n < (m + 1) 2^k."""
        k = max(n.bit_length() - 3 * self.digits, 0)
        return n >> k, int(k > 0), k

    @functools.cached_property
    def pi(self) -> Interval:
        """pi by Machin's formula, 16 atan(1/5) - 4 atan(1/239), in integers scaled by 2^bits: each term floored
        (off by under 1), the alternating tail under 1."""
        one = 1 << int(3.33 * self.digits) + 16

        def atan_inverse(n: int) -> tuple[int, int]:        # (atan(1/n) one, within its second entry)
            total, power, k = 0, one // n, 0
            while power:
                total += (-1) ** k * (power // (2 * k + 1))
                power //= n * n
                k += 1
            return total, k + 1
        (a, ea), (b, eb) = atan_inverse(5), atan_inverse(239)
        middle, error = 16 * a - 4 * b, 16 * ea + 4 * eb
        return self.value(Fraction(middle - error, one))[0], self.value(Fraction(middle + error, one))[1]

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
        """ln(1 + e^t), increasing in t: each end in its direction (`depth_law`'s transfer)."""
        return self._softplus(t[0], self.down, self.near.next_minus), self._softplus(t[1], self.up, self.near.next_plus)

    def _softplus(self, t: Decimal, ctx: Context, step) -> Decimal:
        """ln(1 + e^-|t|), plus t where t > 0, each operation rounded by ``ctx`` or widened by ``step``."""
        tail = step(self.near.ln(ctx.add(Decimal(1), max(step(self.near.exp(t.copy_abs().copy_negate())), ZERO))))
        return ctx.add(t, tail) if t > 0 else tail


@functools.cache
def _arithmetic(digits: int) -> Arithmetic:
    return Arithmetic(digits)


def _precisions():
    """START digits, doubled while at most CAP: a caller still undecided after the last refuses (`UNDECIDED`)."""
    digits = START
    while digits <= CAP:
        yield _arithmetic(digits)
        digits *= 2


UNDECIDED = f"undecided at precision {START << (CAP // START).bit_length() - 1} digits"    # the last tried


def _same(below: float, above: float) -> bool:
    return below == above and math.isfinite(below) and math.copysign(1, below) == math.copysign(1, above)


BEYOND = Fraction(2) ** 1024       # where inf's rounding interval starts: the overflow threshold is its midpoint
LARGEST = Fraction(sys.float_info.max)


def rounded(log: Callable[[Arithmetic], Interval],
            is_exactly: Callable[[Fraction], bool | None] | None = None) -> float:
    """The float e^log rounds to (`nearest`)."""
    return nearest(lambda a: a.exp(log(a)), is_exactly)


def nearest(value: Callable[[Arithmetic], Interval],
            is_exactly: Callable[[Fraction], bool | None] | None = None) -> float:
    """The float ``value`` rounds to: once both ends of its interval round to one float, or to adjacent floats (+-inf
    past the largest) whose midpoint ``is_exactly`` decides is the value (then half-even); ValueError where it rounds
    past the float range or stays undecided at CAP digits."""
    for a in _precisions():
        low, high = value(a)
        below, above = float(low), float(high)
        if math.isinf(below) and below > 0 or math.isinf(above) and above < 0:
            raise ValueError("the value exceeds the float range")
        if _same(below, above):
            return below
        if is_exactly is not None and math.nextafter(below, math.inf) == above:
            middle = ((Fraction(below) if below > -math.inf else -BEYOND)
                      + (Fraction(above) if above < math.inf else BEYOND)) / 2
            if low <= middle <= high and is_exactly(middle):
                if abs(middle) == BEYOND - Fraction(2) ** 970:     # the overflow threshold rounds half-even to inf
                    raise ValueError("the value exceeds the float range")
                return float(middle)
    raise ValueError(UNDECIDED)


def _toward(x, up: bool) -> float:
    """The float nearest ``x`` >= 0 (a Decimal or Fraction) on its side: up or toward 0; past the largest float, inf
    up and the largest float down."""
    if x > LARGEST:
        return math.inf if up else float(LARGEST)
    f = float(x)
    if Fraction(f) == x:
        return f
    if up:
        return math.nextafter(f, math.inf) if Fraction(f) < x else f
    return math.nextafter(f, 0) if Fraction(f) > x else f


def directed(value: Callable[[Arithmetic], Interval], up: bool,
             is_value: Callable[[Fraction], bool | None] | None = None) -> float:
    """``value`` (positive) rounded up or toward 0: once both ends of its interval round to one float, or to adjacent
    ones the nearer of which ``is_value`` decides is the value itself; ValueError where undecided at CAP digits."""
    for a in _precisions():
        low, high = value(a)
        ends = _toward(low, up), _toward(high, up)
        if ends[0] == ends[1]:
            return ends[0]
        candidate = ends[0] if up else ends[1]      # the only float that can be the value itself
        if (is_value is not None and ends[1] == math.nextafter(ends[0], math.inf) and low <= candidate <= high
                and is_value(Fraction(candidate))):
            return candidate
    raise ValueError(UNDECIDED)


Term = tuple[Fraction, Fraction]      # (x, g): the factor x^g, x > 0


def _memoised(f):
    """``f`` cached on its terms (as a tuple): coefficients and crossovers repeat across parameters and calls."""
    cached = functools.lru_cache(maxsize=1 << 12)(f)

    @functools.wraps(f)
    def call(terms, *args):
        return cached(tuple(terms), *args)
    return call


def _product_log(terms: list[Term]) -> Callable[[Arithmetic], Interval]:
    def log(a: Arithmetic) -> Interval:
        total = a.value(Fraction(0))
        for x, g in terms:
            if g and x != 1:
                total = a.add(total, a.ln(x) if g == 1 else a.mul(a.value(g), a.ln(x)))
        return total
    return log


def log_enclosure(terms: list[Term]) -> Callable[[Arithmetic], Interval]:
    """ln prod x^g as an interval at each precision (an `Arithmetic` value function, `nearest` / `sign`)."""
    return _product_log(terms)


def enclosure(terms: list[Term]) -> Callable[[Arithmetic], Interval]:
    """prod x^g as an interval at each precision (an `Arithmetic` value function, `nearest` / `sign`)."""
    log = log_enclosure(terms)
    return lambda a: a.exp(log(a))


def exact_product(terms: list[Term]) -> Fraction | None:
    """prod x^g where every factor is rational within ROOT_BUDGET (`exact_power`); None otherwise."""
    out = Fraction(1)
    for x, g in terms:
        if (factor := exact_power(x, g)) is None:
            return None
        out *= factor
    return out


def _nearest_float(x: Fraction) -> float:
    try:
        return float(x)
    except OverflowError:
        raise ValueError("the value exceeds the float range") from None


@_memoised
def product(terms: list[Term]) -> float:
    """prod x^g (x > 0, rational g) rounded once: exactly (Python's rational-to-float division is correctly rounded)
    where every factor is rational, else `rounded` with a midpoint tie decided by `product_is_one`; ValueError past
    the float range or where undecided. Domain: at most TERMS factors, x of at most OPERAND_BITS bits, g's numerator
    and denominator at most 2^EXPONENT_BITS, |log2 of the product| at most SPAN_BITS."""
    if (exact := exact_product(terms)) is not None:
        return _nearest_float(exact)
    return rounded(_product_log(terms), lambda m: product_is_one([*terms, (m, Fraction(-1))]))


@_memoised
def bound(terms: list[Term], up: bool) -> float:
    """prod x^g rounded up or toward 0 (`directed`), exact where the value is a float; past the float range inf up and
    the largest float down (domain: `product`). Comparisons of a float with it are then exact: no float lies between
    the value and it."""
    if (exact := exact_product(terms)) is not None:
        return _toward(exact, up)
    log = _product_log(terms)
    return directed(lambda a: a.exp(log(a)), up, lambda f: product_is_one([*terms, (f, Fraction(-1))]))


def times(x: float | Fraction, terms: list[Term]) -> float:
    """x prod x_i^g_i (x of either sign) rounded once (`product`)."""
    if x == 0:
        return 0.0
    value = product([(Fraction(abs(x)), Fraction(1)), *terms])
    return value if x > 0 else -value


def _floor(terms: list[Term]) -> int:
    """The largest integer at most prod x^g: exact where the factors are rational, else bisected by `sign_of_log`
    between the ends of the value's interval, taken at the precision where they lie within a few integers (domain:
    `product`)."""
    if (exact := exact_product(terms)) is not None:
        return math.floor(exact)
    log = _product_log(terms)
    for a in _precisions():
        low, high = a.exp(log(a))
        below, above = math.floor(low) - 1, math.floor(high) + 1       # value >= below (or below < 1), value < above
        if above - below <= 4:
            break
    else:
        raise ValueError(UNDECIDED)
    while above - below > 1:
        middle = (below + above) // 2
        if middle <= 0 or sign_of_log([*terms, (Fraction(middle), Fraction(-1))]) >= 0:
            below = middle
        else:
            above = middle
    return below


def nearest_integer(terms: list[Term]) -> int:
    """prod x^g rounded to the nearest integer, half-even, decided exactly (`_floor`, the half by `sign_of_log`)."""
    n = _floor(terms)
    side = sign_of_log([*terms, (n + Fraction(1, 2), Fraction(-1))])
    return n + 1 if side > 0 or side == 0 and n % 2 else n


def floor_ceil(terms: list[Term]) -> tuple[int, int]:
    """The integers just below and above prod x^g (equal where it is one), decided exactly."""
    n = _floor(terms)
    return n, n if n > 0 and sign_of_log([*terms, (Fraction(n), Fraction(-1))]) == 0 else n + 1


def one_minus(terms: list[Term]) -> float:
    """1 - prod x^g rounded once (`nearest`; domain: `product`), a midpoint tie decided by `product_is_one`."""
    if (exact := exact_product(terms)) is not None:
        return _nearest_float(1 - exact)
    if product_is_one(terms):       # exactly 0, which intervals cannot round (its two signed zeros differ)
        return 0.0
    log = _product_log(terms)
    return nearest(lambda a: a.sub(a.value(Fraction(1)), a.exp(log(a))),
                   lambda m: m < 1 and product_is_one([*terms, (1 - m, Fraction(-1))]))


@_memoised
def sign_of_log(terms: list[Term]) -> int:
    """The sign of ln prod x^g: 0 by `product_is_one`, else once the log's interval excludes 0 (domain: `product`);
    ValueError where undecided at CAP digits."""
    return 0 if product_is_one(terms) else sign(_product_log(terms))


def sign(value: Callable[[Arithmetic], Interval]) -> int:
    """The sign of a nonzero ``value``: once its interval excludes 0; ValueError where undecided at CAP digits."""
    for a in _precisions():
        low, high = value(a)
        if low > 0 or high < 0:
            return 1 if low > 0 else -1
    raise ValueError(UNDECIDED)
