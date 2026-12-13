"""`softmax_moments`: the Gamma-identity quadrature against independent references, inside its stated bound."""
import math
from fractions import Fraction

import numpy as np
import pytest

from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT, WEIGHTED_SUM_FOURTH_MOMENT
from tensor_engine.softmax_moments import KEY, VARIANCE, expect, row_moments
from tests import bands


def _evaluate(poly, p, v=None):
    """A summed `KeyPoly` at weights ``p`` (draws, keys) and per-key ``v``."""
    v = np.ones(p.shape[-1]) if v is None else v
    return sum(c * math.prod((v ** j * p ** r).sum(axis=-1) for r, j in key[1]) for key, c in poly.terms.items())


def test_the_laplace_enclosure_holds_the_two_key_identity():
    """Exchangeability and sum p = 1 give E p_1² + E p_1 p_2 = 1/2."""
    low, high = row_moments(2, 0, 1., 2).bounds({((2,), 0): 1, ((1, 1), 0): 1})
    assert low <= Fraction(1, 2) <= high


def test_moments_match_independent_draws_within_their_band():
    """A row of 5 Gaussian keys at RMS 1.5, 2 constant keys and a sink of logit 0.5, against 400 000 fresh draws per
    moment, the band calibrated on the draws' own spread (8 moments tested)."""
    gaussian, constant, sigma, sink = 5, 2, 1.5, 0.5
    s = np.random.default_rng(11).standard_normal((400_000, gaussian)) * sigma
    z = np.exp(s).sum(1) + constant + math.exp(sink)
    q, c = np.exp(s) / z[:, None], 1 / z
    m = row_moments(gaussian, constant, sigma, 4, sink)
    draws = {((1,), 0): q[:, 0], ((), 1): c, ((2,), 0): q[:, 0] ** 2, ((1, 1), 0): q[:, 0] * q[:, 1],
             ((1,), 1): q[:, 0] * c, ((4,), 0): q[:, 0] ** 4, ((2, 2), 0): q[:, 0] ** 2 * q[:, 1] ** 2, ((), 4): c ** 4}
    for key, x in draws.items():
        assert abs(m.read({key: 1}) - x.mean()) <= bands.mean(x, tests=len(draws)), key


def test_degenerate_rows_are_uniform():
    m = row_moments(3, 2, 0.0, 4)
    assert m.bounds({((2, 1), 1): 1}) == (Fraction(1, 625),) * 2
    assert m.bounds({((1, 1, 1, 1), 0): 1}) == (0, 0)
    assert row_moments(3, 0, 1.0, 2).bounds({((1,), 1): 1}) == (0, 0)
    assert row_moments(1, 0, 256., 2).bounds({((2,), 0): 1}) == (1, 1)


def test_key_polynomials_evaluate_the_claims_formulas():
    """The claims' fixed-weight formulas run on `KEY` and `VARIANCE` give the same values as on arrays."""
    rng = np.random.default_rng(3)
    p, v = rng.dirichlet(np.ones(6), size=5), rng.uniform(0.5, 2.0, 6)
    np.testing.assert_allclose(_evaluate(SOFTMAX_BACKWARD_SECOND_MOMENT.formula(KEY), p),
                               SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p), rtol=1e-13)
    a = KEY ** 2 * VARIANCE
    fourth = WEIGHTED_SUM_FOURTH_MOMENT.formula(a.sum(), (a ** 2).sum(), 9.0)
    c2 = p ** 2 * v
    np.testing.assert_allclose(_evaluate(fourth, p, v), WEIGHTED_SUM_FOURTH_MOMENT.formula(
        c2.sum(1), (c2 ** 2).sum(1), 9.0), rtol=1e-13)
    with pytest.raises(ValueError, match="summed"):
        expect(KEY ** 2, 4, 0, 1.0)


def test_weighted_expectations_sum_over_distinct_keys():
    """E Sum_k v_k p_k^2 and E (Sum_k v_k p_k^2)^2 against their expansion in the distinct-key table."""
    v = np.array([1.0, 4.0, 0.25, 2.0])
    m = row_moments(4, 0, 1.2, 4)
    s2 = expect((KEY ** 2 * VARIANCE).sum(), 4, 0, 1.2, v=v)
    assert s2 == pytest.approx(v.sum() * m.read({((2,), 0): 1}), rel=1e-13)
    square = expect((KEY ** 2 * VARIANCE).sum() ** 2, 4, 0, 1.2, v=v)
    cross = v.sum() ** 2 - (v ** 2).sum()
    assert square == pytest.approx((v ** 2).sum() * m.read({((4,), 0): 1}) + cross * m.read({((2, 2), 0): 1}), rel=1e-13)


def test_a_signed_read_refines_even_when_both_entries_pass(monkeypatch):
    from tensor_engine import softmax_moments
    from tensor_engine.errors import DerivationError

    # Both terms are narrow to 1e-4; subtracting them loses three digits.
    def entry(g, c, s, sink, parts, e, level):
        low = Fraction(2505 if parts == (2,) else 2495, 10000)
        width = 0 if level else Fraction(1 if parts == (2,) else 2, 100000)
        return low, low + width

    m = row_moments(2, 0, 1., 2)
    terms = {((2,), 0): 1, ((1, 1), 0): -1}
    monkeypatch.setattr(softmax_moments, "_entry", entry)
    assert m.read(terms) == 0.001
    monkeypatch.setattr(softmax_moments, "_entry", lambda *args: entry(*args[:-1], 0))
    with pytest.raises(DerivationError, match="wider than"):
        m.read(terms)


@pytest.mark.parametrize("constant,sink", [(1, 0.), (2, 0.5)])
def test_peak_grid_and_complement_power_preserve_the_sink_identities(constant, sink):
    """Visible mass and its square against 1-exp(b)c and 1-2exp(b)c+exp(2b)c²."""
    import mpmath as mp
    g = 258
    m = row_moments(g, constant, 6., 2, sink)
    mass = m.bounds({((1,), 0): g, ((), 1): constant})
    square = m.bounds({((2,), 0): g, ((1, 1), 0): g * (g - 1), ((1,), 1): 2 * g * constant,
                       ((), 2): constant ** 2})

    def ends(pair):
        return tuple(mp.mpf(q.numerator) / q.denominator for q in pair)

    with mp.workdps(40):
        b = mp.exp(sink)
        a, c = ends(m.bounds({((), 1): 1}))
        d, e = ends(m.bounds({((), 2): 1}))
        lo, hi = ends(mass)
        assert lo <= 1 - b * a and 1 - b * c <= hi
        lo, hi = ends(square)
        assert lo <= 1 - 2 * b * a + b*b*e and 1 - 2 * b * c + b*b*d <= hi
        assert e - d <= 1e-4 * d


def test_constant_dominated_row_keeps_the_small_share():
    m = row_moments(4, 4096, 1., 1)
    q = m.read({((1,), 0): 1})
    c = m.read({((), 1): 1})
    assert 0 < 4 * q < .01
    assert abs(4 * q + 4096 * c - 1) <= 2e-16


@pytest.mark.parametrize("sigma,level", [(0.01, 0), (3., 1)])
def test_two_key_mixed_power_against_logistic_integral(sigma, level):
    import mpmath as mp
    low, high = row_moments(1, 1, sigma, 4).bounds({((1,), 3): 1}, level)
    with mp.workdps(50):
        value = mp.quad(lambda z: mp.npdf(z) * mp.exp(sigma*z) / (1 + mp.exp(sigma*z)) ** 4, [-mp.inf, 0, mp.inf])
        assert mp.mpf(low.numerator) / low.denominator <= value <= mp.mpf(high.numerator) / high.denominator


def test_tiny_logits_keep_a_signed_contraction_below_float_resolution():
    """E p₁(p₁-p₂) = ½ E tanh²(σ Z/√2) = σ²/4 + O(σ⁴); separate float reads would give zero."""
    from tensor_engine.primitives.softmax import row_law
    sigma = 1e-10
    law = row_law([[True, True]], sigma, 2)
    difference = np.array([[1., -1.], [0., 0.]])
    value, = law.expect((("t", "ij"),), [(difference, "ij")], "t")
    assert value == pytest.approx(sigma ** 2 / 4, abs=0., rel=1e-14)


def test_row_contraction_refines_after_signed_operands(monkeypatch):
    from tensor_engine import softmax_moments
    from tensor_engine.primitives import softmax

    # Both class means already pass at level zero, but their difference does not.
    def entry(g, c, s, sink, parts, e, level):
        low = Fraction(501 if parts else 499, 1000)
        width = 0 if level else Fraction(1 if parts else 2, 100000)
        return low, low + width

    monkeypatch.setattr(softmax_moments, "_entry", entry)
    monkeypatch.setattr(softmax, "_pattern_coefficients", softmax._pattern_coefficients.__wrapped__)
    law = softmax.row_law([[True, True]], 1., 1, [False, True])
    value, = law.expect((("t", "i"),), [(np.array([1., -1.]), "i")], "t")
    assert value == 0.002
