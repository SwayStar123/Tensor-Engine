"""`symbolic_betas`: exact orders of filter coefficients on beta clocks, and `sde._squared_weight_ratio` built on them."""
import dataclasses
from fractions import Fraction
from unittest import mock

from tensor_engine import calculus
from tensor_engine.calculus import Elementwise, MemoryClocks, transform_rule_data
from tensor_engine.symbolic_betas import Gaps, Lead, lead
from tensor_engine.linear_filter import Filter
from tensor_engine.sde import H, _squared_weight_ratio

B1, B2 = Gaps.betas()
G1, G2 = 1 - B1, 1 - B2


def test_a_polynomials_order_is_its_least_monomial_on_the_clocks_and_large_coefficients_do_not_move_it():
    assert lead(G1 + 1e8 * G1 * G1, (Fraction(1, 2), 1)) == Lead(Fraction(1, 2), 1)
    assert lead(G1 ** 2 + G2, (Fraction(1, 8), 1)) == Lead(Fraction(1, 4), 1)
    assert lead(B1 * G2 / B2, (1, Fraction(5, 4))) == Lead(Fraction(5, 4), 1)


def test_a_leading_sign_is_certified_on_the_unit_box_or_read_at_the_given_constants():
    # (1 - g1) g1 > 0 on (0, 1); 3 g2 - g1 on one order has the constants' sign
    assert lead(B1 * G1, (0, 0)) == Lead(Fraction(0), 1)
    mixed = 3 * G2 - G1
    assert lead(mixed, (1, 1)) == Lead(Fraction(1), None)
    assert lead(mixed, (1, 1), (Fraction(1, 2), Fraction(1, 2))).sign == 1
    assert lead(mixed, (1, 1), (Fraction(3, 4), Fraction(1, 4))).sign == 0      # vanishes there: not read


def test_exact_arithmetic_cancels_exactly():
    assert (B1 * G2 / B2) * B2 == B1 * G2
    assert lead(G1 - G1, (1, 1)) is None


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
    v, negative, error = _squared_weight_ratio(transform_rule_data(transform, memory_clocks=MemoryClocks(*clocks)),
                                               clocks, None)
    assert (v, negative, error) == (H / 2, False, None)


def test_a_filter_too_large_to_expand_is_refused():
    transform = _constructed(lambda b: Filter((b[0] ** 46500,), ((1 - b[0], b[0]),)))
    v, _, error = _squared_weight_ratio(transform_rule_data(transform, memory_clocks=MemoryClocks(H, H)), (H, H), None)
    assert v is None and "not evaluated at symbolic betas" in error
