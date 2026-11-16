"""`cubic_response`: the executed quintic's cubic coefficient per shape against the round-2 Muon referee's P102
Monte Carlo (`cl-referee-muon-r2:referee/muon_r2/p102_cubic.out`, 4e6 draws at 8x8) and its own (exact) limits."""
import math

import numpy as np
import pytest

from tensor_engine.calculus import MUON
from tensor_engine.cubic_response import cubic_response, purity

Q = MUON.transform.singular_value_rules().singular_value_map
SE = 3                  # standard errors a seeded estimate may sit from the referee's


@pytest.fixture(scope="module")
def square8():
    return cubic_response(Q, 8, 8)


def test_eight_by_eight_matches_the_referee(square8):
    """beta_88 = -0.0468076, alpha = 0.0044807, rank-one k = -0.0423 (not -0.0391); j = 0.268313, S = 6.7130."""
    assert abs(square8.beta + 0.0468076) <= SE * square8.beta_se
    assert abs(square8.alpha - 0.0044807) <= SE * square8.purity_mean * square8.beta_se
    assert abs(-square8.kappa(1.0) + 0.0423268) <= SE * square8.kappa_se(1.0)
    assert (square8.j, square8.noise) == pytest.approx((0.268313, 6.7130), rel=2e-3)


def test_kappa_is_affine_in_purity_and_its_extreme_is_rank_one_at_a_square(square8):
    assert square8.purity_range == (1 / 8, 1.0)
    assert square8.kappa_extreme == square8.kappa(1.0) > abs(square8.kappa(1 / 8))
    middle = (square8.kappa(1 / 8) + square8.kappa(1.0)) / 2
    assert square8.kappa((1 / 8 + 1) / 2) == pytest.approx(middle, rel=1e-12)
    assert square8.window(1.0) == pytest.approx(math.sqrt(0.1 / square8.kappa(1.0)) / 8, rel=1e-12)


@pytest.mark.parametrize("m, samples, expected", [(16, 100_000, -4.6), (64, 5_000, -27.6),
                                                  pytest.param(256, 200, -128.7, marks=pytest.mark.slow)])
def test_rank_one_coefficient_grows_with_size(m, samples, expected):
    """d k_rank1 = -4.6, -27.6, -128.7 at 16^2, 64^2, 256^2 (the referee's, one decimal)."""
    cubic = cubic_response(Q, m, m, samples)
    assert m * m * -cubic.kappa(1.0) == pytest.approx(expected, abs=0.05 + SE * m * m * cubic.kappa_se(1.0))


def test_tall_shape_flips_the_rank_one_sign():
    """At 12x192 the rank-one k is positive, +4.9e-4: the response grows there, so the extreme kappa is negative."""
    cubic = cubic_response(Q, 12, 192, 20_000)
    assert abs(-cubic.kappa(1.0) - 4.906e-4) <= SE * cubic.kappa_se(1.0)
    assert cubic.kappa_extreme == cubic.kappa(1.0) < 0


def test_vector_cubic_is_exact():
    """A vector: tau = 1 for every direction and k = -1 / (2 (d + 2)), -1/20 at d = 8 (P102, the HyperP vector step)."""
    cubic = cubic_response(Q, 1, 8, 1_000)
    assert (cubic.beta, cubic.beta_se, -cubic.kappa(1.0)) == (0.0, 0.0, -1 / 20)


def test_seeded_and_purity_is_the_quartic_spectral_sum():
    assert cubic_response(Q, 4, 6, 2_000) == cubic_response(Q, 4, 6, 2_000)
    assert cubic_response(Q, 4, 6, 2_000, seed=1) != cubic_response(Q, 4, 6, 2_000)
    assert purity(np.diag([3.0, 0, 0])) == 1.0 and purity(np.eye(4)) == pytest.approx(1 / 4)
