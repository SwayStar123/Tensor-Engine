"""Differential tests of the floats that decide coefficients and crossovers (`certified`, `Mono.value`, the torch
groups' betas, `crossover`, `solve._eps_crossing`, `precision.quantity`, `tp.compare`) against mpmath at 300 digits or
exact rationals, over draws built to sit on and next to exact ties and float midpoints."""
import math
import random
import sys
from fractions import Fraction

import mpmath
import pytest

from tensor_engine import certified
from tensor_engine.crossover import BaseCount, Crossover, _pair
from tensor_engine.exponents import Envelope, Mono
from tensor_engine.precision.quantity import Quantity
from tensor_engine.solve import _eps_crossing

DIGITS = 300


@pytest.fixture(autouse=True)
def _precision():
    """The references' precision, whatever another test file in this worker set mpmath's global one to."""
    with mpmath.workdps(DIGITS):
        yield


def equals(terms, q: Fraction) -> bool:
    """prod x^g == q exactly, by integer powers after clearing the exponents' denominators (small in these draws)."""
    clear = math.lcm(*(g.denominator for _, g in terms))
    return math.prod((x ** int(g * clear) for x, g in terms), start=Fraction(1)) == q ** clear


def mp(x) -> mpmath.mpf:
    x = Fraction(x)
    return mpmath.mpf(x.numerator) / x.denominator


def value(terms) -> mpmath.mpf:
    """prod x^g at 300 digits."""
    return mpmath.fprod(mpmath.power(mp(x), mp(g)) for x, g in terms)


def rational(terms) -> Fraction | None:
    """prod x^g where every factor is rational (an integer root candidate from mpmath, checked exactly), else None."""
    out = Fraction(1)
    for x, g in terms:
        roots = [int(mpmath.nint(mpmath.root(n, g.denominator))) for n in (x.numerator, x.denominator)]
        if any(r ** g.denominator != n for r, n in zip(roots, (x.numerator, x.denominator))):
            return None
        out *= Fraction(*roots) ** g.numerator
    return out


def rounded(terms, up: bool | None) -> float:
    """prod x^g rounded like `reference`, exactly where it is a product of rational factors."""
    exact = rational(terms)
    return reference(value(terms), up, terms) if exact is None else exact_reference(exact, up)


def reference(v: mpmath.mpf, up: bool | None, terms=None) -> float:
    """``v`` (>= 0) rounded to nearest (half-even, None; an irrational has no tie), or up or down where it is prod x^g
    over ``terms`` (exactly a float, checked in rationals: that float); past the largest float, down is the largest."""
    if up is False and v > sys.float_info.max:
        return sys.float_info.max
    f = float(v) if abs(v) < 2 ** 1024 else math.copysign(math.inf, v)
    if up is None or math.isinf(f) or equals(terms, Fraction(f)):
        return f
    if up and mpmath.mpf(f) < v:
        return math.nextafter(f, math.inf)
    return math.nextafter(f, 0) if not up and mpmath.mpf(f) > v else f


def exact_reference(x: Fraction, up: bool | None) -> float:
    """A rational rounded like `reference`, decided exactly."""
    if up is False and x > sys.float_info.max:
        return sys.float_info.max
    try:
        f = float(x)
    except OverflowError:
        return math.inf
    if up is not None and Fraction(f) != x and (Fraction(f) < x) == up:
        return math.nextafter(f, math.inf if up else 0)
    return f


def draws(seed: int, count: int):
    """(terms, the exact product where the draw builds a rational one, else None): width-like ratios, exact powers
    (x = b^q under g = p / q), cancelling pairs (b^g b^-g times s^(2 / 2)) and float midpoints (or 1e-60 off them)
    times an exact unit."""
    rng = random.Random(seed)
    sizes = [32 * k for k in range(1, 129)] + [3, 7, 96, 384, 768, 1769, 2397, 4093]
    for _ in range(count):
        kind = rng.randrange(4)
        g = Fraction(rng.randint(-12, 12), rng.randint(1, 6)) or Fraction(1, 2)
        if kind == 0:
            yield [(Fraction(rng.choice(sizes), rng.choice(sizes)), Fraction(rng.choice((-1, 1)) * rng.randint(1, 6),
                                                                             rng.randint(1, 6)))
                   for _ in range(rng.randint(1, 3))], None
        elif kind == 1:
            b = Fraction(rng.randint(2, 40), rng.randint(1, 40))
            yield [(b ** g.denominator, g)], b ** g.numerator
        elif kind == 2:
            b, size = Fraction(rng.choice(sizes), rng.choice(sizes)), Fraction(rng.choice(sizes))
            yield [(b, g), (b, -g), (size ** 2, Fraction(1, 2))], size
        else:
            f = rng.uniform(0.5, 4) * 2.0 ** rng.randint(-60, 60)
            x = (Fraction(f) + Fraction(math.nextafter(f, math.inf))) / 2
            x *= rng.choice((1, 1 + Fraction(1, 10 ** 60), 1 - Fraction(1, 10 ** 60)))
            b = Fraction(rng.choice(sizes))
            yield [(x, Fraction(1)), (b, Fraction(1, 3)), (b, Fraction(-1, 3))], x


@pytest.mark.parametrize("seed", range(3))
def test_products_round_as_the_reference(seed):
    """`product` (nearest), `bound` (up / down) and `sign_of_log` against exact rationals where the draw is one, else
    mpmath, on every draw."""
    for terms, exact in draws(seed, 150):
        v = value(terms)
        expected = [exact_reference(exact, up) if exact is not None else reference(v, up, terms)
                    for up in (None, True, False)]
        assert [certified.product(terms), *(certified.bound(terms, up) for up in (True, False))] == expected, terms
        sign = 0 if equals(terms, Fraction(1)) else 1 if v > 1 else -1
        assert certified.sign_of_log(terms) == sign, terms


def test_one_minus_rounds_once():
    """1 - c prod x^g against mpmath, c near 1 - beta for betas near 1."""
    rng = random.Random(7)
    for _ in range(200):
        c = Fraction(1) - Fraction(rng.choice((0.9, 0.99, 0.999, 0.95, 0.5)))
        ratio = Fraction(rng.randint(1, 4096), rng.randint(1, 4096))
        terms = [(c, Fraction(1)), (ratio, Fraction(rng.randint(-4, 4), 2))]
        assert certified.one_minus(terms) == reference(1 - value(terms), None), terms


@pytest.mark.parametrize("seed", range(2))
def test_a_mono_value_is_the_correctly_rounded_coefficient(seed):
    """`Mono.value` at exact ratios and a base scale: one rounding of scale prod r^p (master: (1/3) power of 64 gave
    3.9999999999999996, a (3/3)^(-1/2 + 1/2) multiplier 0.9999999999999999)."""
    rng = random.Random(seed)
    sizes = [96, 128, 256, 384, 704, 768, 1000, 1024, 4096, 3, 6, 64]
    for _ in range(300):
        powers = {axis: Fraction(rng.randint(-4, 4), rng.randint(1, 3)) for axis in ("width", "depth")}
        ratios = {axis: Fraction(rng.choice(sizes), rng.choice(sizes)) for axis in powers}
        scale = rng.choice((1, 3e-3, 0.02, 1e-8))
        terms = [(Fraction(scale), Fraction(1))] + [(ratios[a], p) for a, p in powers.items() if p]
        assert Mono.of(**powers).value(ratios, scale) == rounded(terms, None), (powers, ratios, scale)
    assert Mono.of(width=Fraction(1, 3)).value({"width": 64.0}) == 4.0
    assert Mono.of(width=Fraction(-1, 2), depth=Fraction(1, 2)).value({"width": 3, "depth": 3}) == 1.0


def test_an_envelope_value_is_the_extreme_of_its_rounded_pieces():
    """max of mins of correctly rounded pieces is the correctly rounded max of mins (rounding is monotone), either sign
    of scale."""
    e = Envelope(((Mono.of(width=Fraction(1, 2)), Mono.of(width=Fraction(1, 3))), (Mono.of(width=Fraction(-1, 2)),)))
    for r in (Fraction(1, 7), Fraction(64), Fraction(5, 3)):
        exact = max(min(value([(r, Fraction(1, 2))]), value([(r, Fraction(1, 3))])), value([(r, Fraction(-1, 2))]))
        assert e.value({"width": r}, 0.02) == reference(exact * mp(0.02), None)
        assert e.value({"width": r}, -1) == -e.value({"width": r})


def test_a_pair_crossover_is_rounded_up_and_compares_exactly():
    """`_pair`'s crossover prod base^-diff/gap (master: base 2, diff 3, gap 1/2 gave 0.015625000000000003, above the
    exact 1/64, so a float at 1/64 read as below it) against mpmath, rounded up."""
    rng = random.Random(3)
    for _ in range(200):
        base, gap = rng.randint(2, 64), Fraction(rng.randint(1, 6), rng.randint(1, 4))
        diff = Fraction(rng.choice((-1, 1)) * rng.randint(1, 6), rng.randint(1, 3))
        claim = _Claim(diff)
        count = BaseCount("n", "a count", Mono(), base)
        found = _pair(claim, {"n": Mono()}, {"width": Fraction(1)}, 0, 1, gap, (count,))
        assert found[1] == rounded([(Fraction(base), -diff / gap)], True), (base, diff, gap)


class _Claim:
    """A claim stub with two terms differing by ``diff`` in one count ``n``."""
    counts = ("n",)
    term_constants = None
    terms_kind = "alternatives"
    power = 1
    name = "stub"

    def __init__(self, diff):
        self.terms = ((("n", diff),), ())


def test_a_scaled_crossover_is_conservative_and_exact_on_ties():
    """`min_ratio` and `max_ratio` round the scaled crossover outward; a gap equal to a float tolerance is within it
    (master compared float(3/10) with 0.3 and read the exact 3/10 > 0.3 as within)."""
    above = Crossover("t", "delta", "width", "c", "identity", Fraction(1), Fraction(0), (), 64.0, 2, None, (), False)
    for tolerance in (0.1, 0.25, 0.3):
        assert above.min_ratio(tolerance) == rounded([(Fraction(64), Fraction(1)),
                                                      (1 / Fraction(tolerance) - 1, Fraction(1, 2))], True)
    gap = Crossover("t", "delta", "width", "c", "identity", Fraction(3, 10), Fraction(0), (), 64.0, 1, None, (), False)
    assert gap.min_ratio(0.3) != 0.0          # 3/10 exceeds the float 0.3
    below = Crossover("t", "delta", "width", "c", "identity", Fraction(-1), Fraction(0), (), 64.0, 2, 1.0, (), False,
                      holds="below")
    exact = [(Fraction(64), Fraction(1)), (1 / Fraction(0.1) - 1, Fraction(-1, 2))]
    assert below.max_ratio(0.1) == rounded(exact, False)


def test_an_eps_crossing_is_rounded_down():
    """eps^(1/e) (master: eps 1e-6, e -3/2 gave 9999.999999999995 off the reference's float; 1e-200 overflowed; a
    value past the float range rounds down to the largest float)."""
    for eps in (1e-6, 1e-12, 1e-3, 1e-5, 1e-8, 3e-7):
        for e in (Fraction(-1, 2), Fraction(-3, 2), Fraction(-1), Fraction(-2, 3)):
            assert _eps_crossing(eps, e) == rounded([(Fraction(eps), 1 / e)], False), (eps, e)
    assert _eps_crossing(1e-200, Fraction(-1, 2)) == sys.float_info.max


def test_a_precision_crossing_is_rounded_down():
    """`Quantity.crossing`: base_size (threshold / base)^(1/p) rounded down, so ``size < base_size`` is exact."""
    rng = random.Random(4)
    for _ in range(200):
        p = Fraction(rng.choice((-2, -1, 1, 2, 3)), rng.choice((1, 2, 3)))
        base, threshold = rng.choice((1.0, 0.5, 3.0, 1e-3)), rng.choice((65504.0, 6.1e-5, 2.0 ** -24, 3.0))
        size = Quantity(Mono.of(width=p), base).crossing(threshold, "width", 256.0)
        assert size == rounded([(Fraction(256), Fraction(1)), (Fraction(threshold) / Fraction(base), 1 / p)], False)


def test_a_built_size_rounds_exactly():
    """`Mono.count` (nearest integer, half-even) and `certified.floor_ceil` on sizes base r^p built to land on, and
    1e-30 beside, integers and half-integers (master: round((343/8)^(1/3)) = round(3.4999999999999996) = 3, the exact
    7/2 rounds half-even to 4; 781 of 7200 exact half-integer sizes base (k/2)^q, q = 2, 3, were rounded wrong)."""
    rng = random.Random(5)
    for _ in range(300):
        q = rng.randint(1, 4)
        nudge = rng.choice((1, 1 + Fraction(1, 10 ** 30), 1 - Fraction(1, 10 ** 30)))
        target = Fraction(rng.randint(1, 400), 2) * nudge
        base = rng.randint(1, 9)
        ratio = (target / base) ** q
        found = Mono.of(width=Fraction(1, q)).count({"width": ratio}, base)
        assert found == round(target), (base, ratio, q)       # Fraction's round is exact and half-even
        floor = math.floor(target)
        assert certified.floor_ceil([(ratio, Fraction(1, q)), (Fraction(base), Fraction(1))]) == (
            floor, floor if floor == target else floor + 1)
    assert Mono.of(width=Fraction(1, 3)).count({"width": Fraction(343, 8)}, 1) == 4


def test_exact_zeros_and_large_values_are_decided():
    """Review: a value exactly 0 through irrational factors (1 - 2^(1/2) 2^(-1/2)) and integer rounding far past 2^53
    are decided, not refused or looped through."""
    assert certified.one_minus([(Fraction(2), Fraction(1, 2)), (Fraction(2), Fraction(-1, 2))]) == 0.0
    assert certified.nearest_integer([(Fraction(10 ** 30), Fraction(1))]) == 10 ** 30
    assert certified.floor_ceil([(Fraction(10 ** 40), Fraction(1, 3))]) == (21544346900318, 21544346900319)
    big = [(Fraction(10 ** 60 + 1), Fraction(1, 2))]
    assert certified.nearest_integer(big) == 10 ** 30 and certified.floor_ceil(big) == (10 ** 30, 10 ** 30 + 1)


def test_kronecker_exponents_are_one_rational():
    """Master rationalised Kronecker's exponents two ways: `Fraction(str(x))` (eps, row blocks, the step's power sum)
    and `Mono * x` (the entry's eigenvalue power), which disagree at a non-dyadic float (0.1 read as 1/10 and as
    3602879701896397 / 2^55). Now they are exact rationals read once; a float is refused (0.3 + 0.2 is not 1/2 in
    binary, so its spelling would decide the eps premise), and Shampoo's are exact."""
    from tensor_engine.calculus import SHAMPOO, Kronecker
    from tensor_engine.exponents import frac
    assert Fraction(str(0.1)) != frac(0.1)                  # the two old readings of one float
    for spelled in ((0.1, 0.1), (0.3, 0.2)):
        with pytest.raises(TypeError, match="not a float"):
            Kronecker(*spelled)
    k = Kronecker(Fraction(3, 10), "1/5")
    assert (k.e_left, k.e_right, k._powers) == (Fraction(3, 10), Fraction(1, 5), Fraction(1, 2))
    assert SHAMPOO.transform.e_left == SHAMPOO.transform.e_right == Fraction(1, 4)


def test_claim_term_constants_are_exact_rationals():
    """A claim's term constants are exact (Lean reads them, crossovers use them): a float is refused, and 2/pi, which
    Python cannot hold, is its stated rational lower bound."""
    from dataclasses import replace

    from tensor_engine.claims.routing import ROUTED_EFFECTIVE_POSITIONS
    from tensor_engine.claims.updates import CLAIMS as UPDATE_CLAIMS
    with pytest.raises(TypeError, match="exact rationals"):
        replace(ROUTED_EFFECTIVE_POSITIONS, term_constants=(1.0, 1.0))
    (two_over_pi, _), = [c.term_constants for c in UPDATE_CLAIMS if c.term_constants is not None]
    assert mp(two_over_pi.lo) < 2 / mpmath.pi < mp(two_over_pi.hi) < mp(two_over_pi.lo) * (1 + mpmath.mpf(10) ** -16)


def test_an_enclosed_constant_is_read_at_its_conservative_end():
    """Review: 2/pi led on one axis and was dropped on another, so one rational bound made one crossover early. Each
    role reads its end (leading low, dropped high): the crossover is never below the exact one."""
    from tensor_engine.claims.core import Enclosure
    pi_lo, pi_hi = Fraction(314159265358979323, 10 ** 17), Fraction(314159265358979324, 10 ** 17)
    claim = _Claim(Fraction(1))
    claim.term_constants = (Enclosure(2 / pi_hi, 2 / pi_lo), Fraction(1))
    count = BaseCount("n", "a count", Mono(), 7)
    for j, k in ((0, 1), (1, 0)):
        found = _pair(claim, {"n": Mono()}, {"width": Fraction(1)}, j, k, Fraction(1, 2), (count,))
        exact = (2 / mpmath.pi) ** (1 if j == 0 else -1)      # the leading constant over the dropped one
        assert mp(found[3]) < exact and mp(found[1]) >= mpmath.mpf(7) ** (-2 * (1 if j == 0 else -1)) / exact ** 2


def test_ties_are_exact_past_the_root_budget():
    """Review: 2^(2/1009) 4^(-1/1009) 3^(2/1013) 9^(-1/1013) 5^(2/1019) 25^(-1/1019) = 1 exactly, inside the domain,
    but its cleared powers exceeded ROOT_BUDGET, so it was undecided; a coprime base decides it."""
    terms = [(Fraction(b), Fraction(2, q)) for b, q in ((2, 1009), (3, 1013), (5, 1019))] + [
        (Fraction(b * b), Fraction(-1, q)) for b, q in ((2, 1009), (3, 1013), (5, 1019))]
    assert certified.product_is_one(terms) and certified.sign_of_log(terms) == 0 and certified.product(terms) == 1.0
    off = [*terms, (Fraction(7), Fraction(1, 10 ** 6))]
    assert not certified.product_is_one(off) and certified.sign_of_log(off) == 1
    assert certified.product_is_one([(Fraction(12), Fraction(1)), (Fraction(18), Fraction(-1)),
                                     (Fraction(3, 2), Fraction(1))])


def test_a_scaled_crossover_is_a_conservative_bound():
    """Review: an above crossover 1/3 is rounded up, and scaling it by 3 rounds up again: the result bounds the exact
    1 from above (never below), and integer term constants read as rationals."""
    from tensor_engine.crossover import _end
    above = Crossover("t", "delta", "width", "c", "identity", Fraction(1), Fraction(0), (),
                      certified.bound([(Fraction(1, 3), Fraction(1))], True), 1, None, (), False)
    assert above.min_ratio(0.25) > 1 and above._scaled(Fraction(3), Fraction(1)) > 1     # (1/0.25 - 1) = 3
    assert _end(1, True) / _end(3, False) == Fraction(1, 3)


def test_the_model_builder_sizes_a_dim_exactly():
    """Review (the shipped builder, `torch_model.Shape.size`): a dim of size width^(1/3) at the base 1 and the ratio
    343/8 is 7/2, which rounds half-even to 4; master built round(3.4999999999999996) = 3."""
    from tensor_engine import Graph
    from tensor_engine.torch_model import Shape
    graph = Graph()
    graph.dim("d", width=Fraction(1, 3), base_size=1)
    assert Shape({"d": 1}, {"width": Fraction(343, 8)}, {}).size(graph, "d") == 4
    assert Shape({"d": 1}, {"width": 343 / 8}, {}).size(graph, "d") == 4      # a float ratio, read as its rational
