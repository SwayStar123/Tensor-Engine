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
