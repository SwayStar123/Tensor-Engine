"""`symbolic_betas`: exact orders of filter coefficients on beta clocks, and `core.filter_report` built on them."""
import dataclasses
import itertools
from fractions import Fraction
from unittest import mock

import mpmath
import numpy as np
import pytest

from tensor_engine import calculus, core
from tensor_engine.calculus import H, Elementwise, MemoryClocks, executed_transforms, transform_rule_data, with_settings
from tensor_engine.symbolic_betas import Gaps, NotRational, ZeroGap, as_gaps
from tensor_engine.linear_filter import Filter
from tensor_engine.exponents import Mono
from tensor_engine.sde import TrainingScale, Undetermined, schedule

B1, B2 = Gaps.betas()
G1, G2 = 1 - B1, 1 - B2


def _total(x, clocks, betas=None):
    return core.filter_report(clocks, betas, Filter((x,))).total


def test_a_polynomials_order_is_its_least_monomial_on_the_clocks_and_large_coefficients_do_not_move_it():
    assert _total(G1 + 1e8 * G1 * G1, (H / 2, H)) == ("pos", H / 2)
    assert _total(G1 ** 2 + G2, (H / 8, H)) == ("pos", H / 4)
    assert _total(B1 * G2 / B2, (H, H * Fraction(5, 4))) == ("pos", H * Fraction(5, 4))


def test_a_leading_sign_is_certified_on_the_unit_box_or_read_at_the_given_constants():
    assert _total(B1 * G1, (H * 0, H * 0)) == ("pos", H * 0)
    mixed = 3 * G2 - G1
    assert _total(mixed, (H, H)) == ("unknown", H)
    assert _total(mixed, (H, H), (0.5, 0.5)) == ("pos", H)
    assert _total(mixed, (H, H), (0.25, 0.75)) == "the sum vanishes identically"


def test_exact_arithmetic_cancels_exactly():
    assert (B1 * G2 / B2) * B2 == B1 * G2
    assert _total(G1 - G1, (H, H)) == "the sum vanishes identically"


def test_a_gap_function_is_kept_in_lowest_terms():
    """A common factor cancels exactly (equal functions are equal, hash alike), so a factor whose leading part vanishes
    at the given constants (g1 - 2 g2 at (1/2, 1/4)) leaves no spurious pole."""
    common = G1 - 2 * G2 + G1 * G2 ** 2
    reduced = (G1 + G2 ** 2) * common / (B1 * B2 + G1)
    unreduced = (G1 + G2 ** 2) * common ** 3 / ((B1 * B2 + G1) * common ** 2)
    assert (unreduced.num, unreduced.den) == (reduced.num, reduced.den) and hash(unreduced) == hash(reduced)
    assert hash(B1 * G1 / G1) == hash(B1)
    probe = G1 - 2 * G2
    assert _total(G1 * probe / probe, (H, H), (0.5, 0.75)) == ("pos", H)


def test_numpy_arithmetic_is_exact_and_other_ufuncs_are_not_rational():
    assert np.float64(2) * B1 - np.float64(1) == 2 * B1 - 1
    for ufunc in (np.sqrt, np.exp, np.log):
        with pytest.raises(NotRational):
            ufunc(B1)


def _constructed(momentum_filter):
    with mock.patch.object(calculus, "_TRANSFORMS", list(calculus._TRANSFORMS)):
        @dataclasses.dataclass(frozen=True)
        class Constructed(Elementwise):
            def momentum_filter(self, betas):
                return momentum_filter(betas)
    return Constructed(damped=False, memory_class="slow")


def test_a_mixed_head_reads_its_least_order():
    """h_0 = (1 - b1)^2 + (1 - b2) and an EMA(b2) tail of weight 1 - b2 on (1/8, 1): sum f ~ 1, sum f^2 ~ h_0^2 + (1 - b2)
    over the run, so v = min(2 min(2/8, 1), 1) = 1/2."""
    transform = _constructed(lambda b: Filter(((1 - b[0]) ** 2 + (1 - b[1]),), ((1 - b[1], b[1]),)))
    clocks = (H / 8, H)
    report = core.filter_report(clocks, None, transform.momentum_filter(Gaps.betas()))
    assert report.ratio == H / 2 and report.nonneg is True


def test_a_filter_too_large_to_expand_is_refused():
    transform = _constructed(lambda b: Filter((b[0] ** 46500,), ((1 - b[0], b[0]),)))
    lr = schedule(transform, TrainingScale.noise_dominated(duration_exponent=None)).lr
    assert isinstance(lr, Undetermined) and "not evaluated at symbolic betas" in lr.reason


def test_a_constant_hashes_as_its_value_and_a_negative_power_of_zero_raises():
    assert as_gaps(1.5) == 1.5 and hash(as_gaps(1.5)) == hash(1.5) and hash(B1 / B1) == hash(1)
    with pytest.raises(ZeroGap):
        (G1 - G1) ** -1
    with pytest.raises(ZeroGap):
        B1 / (G1 - G1)
    with pytest.raises(TypeError):
        Filter((1j,))


def _x(b):
    return 3 * (1 - b[1]) - (1 - b[0]) + (1 - b[0]) ** 2       # leading part 3 g2 - g1: zero at betas (0.25, 0.75)


@pytest.mark.parametrize("momentum_filter, clocks, betas", [
    (lambda b: Filter((_x(b), -_x(b) + (1 - b[0]) ** 3), (((1 - b[0]) ** 5, b[0]),)), (H / 4, H / 4), (0.25, 0.75)),
    (lambda b: Filter((_x(b), -_x(b) + (1 - b[0]) ** 3)), (H / 4, H / 4), (0.25, 0.75)),
    (lambda b: Filter((1 - b[1],), (((1 - b[0]) ** 3 / (3 * (1 - b[1]) ** 2 - (1 - b[0]) + (1 - b[0]) ** 2), b[0]),)),
     (H / 4, H / 8), (0.25, 0.5)),
], ids=["head", "heads_only", "denominator"])
def test_a_vanishing_part_at_the_given_betas_exposes_the_next_order(momentum_filter, clocks, betas):
    data = transform_rule_data(_constructed(momentum_filter), memory_clocks=MemoryClocks(*clocks))
    v = core.filter_report(clocks, betas, data.momentum_filter(Gaps.betas())).ratio
    if clocks[0] == clocks[1]:     # heads of order H/2, sum of order 3H/4
        assert v == f"the squared-weight ratio {-H / 2} grows on some ray"
    else:                          # denominator g1² leaves an EMA tail
        assert v == H / 4


DIGITS = 120
PROBES = (mpmath.mpf(10) ** -40, mpmath.mpf(10) ** -46)     # t = B/D, corrections O(t^(1/4)) <= 1e-10
GRID = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(5, 4), Fraction(2))


def _truncated_ratio(filt, gaps, steps):
    """sum f^2 / (sum f)^2 over the run's K steps, exactly: the heads and each tail's (pair's) truncated geometric sum."""
    taps = [as_gaps(x).evaluate(gaps) for x in filt.taps]
    tails = [(as_gaps(c).evaluate(gaps), as_gaps(r).evaluate(gaps)) for c, r in filt.tails]
    heads = [tap + (sum(c * r ** k for c, r in tails) if k else 0) for k, tap in enumerate(taps)]
    length = len(heads)
    total = sum(heads) + sum(c * (r ** length - r ** steps) / (1 - r) for c, r in tails)
    squares = sum(h * h for h in heads) + sum(c * d * ((r * q) ** length - (r * q) ** steps) / (1 - r * q)
                                              for c, r in tails for d, q in tails)
    return squares / total ** 2


def _exact_exponent(filt, betas, powers):
    """The exponent of max(sum f^2 / (sum f)^2, B/D) between the two probes, f at gaps (1 - betas) (B/D)^powers."""
    base = [mpmath.mpf(1) - mpmath.mpf(b) for b in betas]
    logs = [mpmath.log(max(_truncated_ratio(filt, [c * t ** float(p) for c, p in zip(base, powers)], int(1 / t)), t))
            for t in PROBES]
    return (logs[0] - logs[1]) / (mpmath.log(PROBES[0]) - mpmath.log(PROBES[1]))


@pytest.mark.parametrize("transform", executed_transforms(), ids=lambda t: t.name)
def test_the_read_alpha_is_the_exact_truncated_ratios_exponent(transform):
    """Against the exact quantity: log max(sum f^2 / (sum f)^2, B/D) between two tiny B/D, f the executed filter at the
    gaps (1 - base) (B/D)^p, its sums truncated at K = D/B steps, for every clock pair the reader derives (each
    transform at slow memory where it runs its group's beta1, at least one pair, refusals only at an open tie)."""
    try:
        transform = with_settings(transform, memory_class="slow")
    except ValueError as reason:        # a composite with a fixed-memory part keeps its class
        assert "incompatible memory classes" in str(reason)
    derived = 0
    with mpmath.workdps(DIGITS):
        for a1, a2 in itertools.product(GRID, GRID):
            if a1 == a2 == 0:
                continue
            data = transform_rule_data(transform, memory_clocks=MemoryClocks(H * a1, H * a2))
            filt = data.momentum_filter(Gaps.betas())
            exact = None
            for betas in (None, (0.9, 0.99)):
                v = core.filter_report((H * a1, H * a2), betas, filt).ratio
                if isinstance(v, str):
                    assert "may cancel" in v and betas is None, v
                    continue
                derived += 1
                # Both reports compare with the same numeric base, even for open betas.
                if exact is None:
                    exact = _exact_exponent(filt, (0.9, 0.99), (a1, a2))
                assert abs(exact - v.get("batch")) < 1e-3, (a1, a2, betas, v, exact)
    assert derived


def test_a_sum_of_squares_set_only_by_squares_of_open_sign_terms_is_refused():
    """Heads g1 - g2 and g2 - g1 + g1^2 (both of open sign on equal clocks a) and a tail g2^2 b2^k: sum f ~ g2 is
    certain, sum f^2 reads 2a from the open heads' squares alone, which vanish together at b1 = b2, where the tail's
    g2^3 sets it: the exact exponent there is a, not 2a - 2a."""
    momentum_filter = lambda b: Filter(((1 - b[0]) - (1 - b[1]), (1 - b[1]) - (1 - b[0]) + (1 - b[0]) ** 2),
                                       (((1 - b[1]) ** 2, b[1]),))
    a = Fraction(1, 2)
    data = transform_rule_data(_constructed(momentum_filter), memory_clocks=MemoryClocks(H * a, H * a))
    v = core.filter_report((H * a, H * a), None, data.momentum_filter(Gaps.betas())).ratio
    assert v == f"terms at order {H} may cancel or vanish"
    with mpmath.workdps(DIGITS):
        assert abs(_exact_exponent(data.momentum_filter(Gaps.betas()), (0.9, 0.9), (a, a)) - a) < 1e-3


@pytest.mark.parametrize("a", [x for x in GRID if x])
def test_mars_lions_open_sign_head_ties_a_certain_square_so_its_alpha_holds_at_equal_betas(a):
    """MARS-Lion's second head c2 - c1 is of open sign on equal clocks (zero at b1 = b2), but its first head's square
    ties it at the least order, so the read alpha holds there too (the differential reads unequal betas only)."""
    transform = with_settings(next(t for t in executed_transforms() if t.name == "mars_lion"), memory_class="slow")
    data = transform_rule_data(transform, memory_clocks=MemoryClocks(H * a, H * a))
    v = core.filter_report((H * a, H * a), None, data.momentum_filter(Gaps.betas())).ratio
    assert not isinstance(v, str)
    with mpmath.workdps(DIGITS):
        exact = _exact_exponent(data.momentum_filter(Gaps.betas()), (0.9, 0.9), (a, a))
    assert abs(exact - v.get("batch")) < 1e-3, (a, v, exact)


def test_truncated_filter_on_independent_batch_and_steps():
    """Both gaps are ≤ 1/(2K), so every tap is between half its initial weight and that weight.
    The first tail carries at least 1/8 of the sum even at fixed batch."""
    clocks = (Mono.of(tokens=-1), Mono.of(batch="1/4", tokens="-5/4"))
    filt = Filter.ema(B1) + Filter.ema(B2)
    report = core.filter_report(clocks, [0.5, 0.5], filt)
    assert report.total == ("pos", Mono.of(batch=-1))
    assert report.ratio == H and report.carried is True
    for batch, steps in itertools.product((1, 16, 512), (16, 256, 4096)):
        first = 1 / (2 * batch * steps)
        second = first / steps ** 0.25
        lag = np.arange(steps)
        tail = first * (1 - first) ** lag
        weights = tail + second * (1 - second) ** lag
        total = weights.sum()
        assert 1 / 4 <= batch * total <= 1
        assert 1 <= steps * (weights @ weights) / total ** 2 <= 4
        assert tail[1:].sum() >= total / 8


def test_duplicate_and_dead_symbolic_tails_agree_with_the_numeric_filter():
    def combined(x):
        return Filter((1,), ((1, x), (0, x))) + Filter((1,), (((1 - x) ** 2, x),))

    filt = combined(B1)
    numeric = combined(0.75)
    assert numeric.tails == ((1.0625, 0.75),)
    assert [(c.evaluate((0.25, 0.5)), r.evaluate((0.25, 0.5))) for c, r in filt.tails] == list(numeric.tails)
    assert core.filter_report((H, H), None, filt).total == ("pos", -H)

    def dead(b):
        return Filter((1 - b[1],), ((1 - b[1], b[1]), (0, b[0])))

    lr = schedule(_constructed(dead), TrainingScale.noise_dominated(duration_exponent=0)).lr
    assert isinstance(lr, Undetermined) and "does not follow its declared first-moment clock" in lr.reason
