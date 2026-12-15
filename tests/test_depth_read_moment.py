"""`key_share`: the share of its sources' mean square a depth read's query gradient sees, over independent uniform keys
(results/pro_answers/P473: the exact integral; its 1 / N expansion and the n = 2 closed form are the checks)."""
import math

import numpy as np
import pytest

from tensor_engine.errors import DerivationError
from tensor_engine.key_share import enclosure, key_share
from tests import bands


def gram_share(rms, cosines) -> float:
    """The share given the keys' cosine matrix, exactly: (r^T (C∘C) r - w^T C w / r^T C r) / A, w = r ∘ (C r)."""
    r, c = np.asarray(rms, dtype=float), np.asarray(cosines, dtype=float)
    w = r * (c @ r)
    return float((r @ (c * c) @ r - w @ c @ w / (r @ c @ r)) / (r @ r))


def spherical(rng, rms, features: int):
    v = rng.standard_normal((len(rms), features))
    return v * (np.asarray(rms)[:, None] * np.sqrt(features) / np.linalg.norm(v, axis=1, keepdims=True))


def test_the_gram_share_is_the_gradients_second_moment_over_an_isotropic_gradient():
    """sum_i |sum_s (v_s . P e_i) u_s|^2 over a basis e_i (an isotropic g off the state, exactly) is N^2 A times
    `gram_share` at the sources' cosines. Negative control: without the projection it is not."""
    rng = np.random.default_rng(0)
    rms, features = [1.0, 0.7, 0.3, 0.3], 12
    v = spherical(rng, rms, features)
    state = v.sum(0)
    keys = v / np.sqrt((v * v).mean(1, keepdims=True))
    norms = np.linalg.norm(v, axis=1)
    expected = features ** 2 * sum(x * x for x in rms) * gram_share(rms, v @ v.T / np.outer(norms, norms))
    off_state = np.eye(features) - np.outer(state, state) / (state @ state)
    for project, same in ((off_state, True), (np.eye(features), False)):
        moment = sum(np.sum(((v @ project[:, i]) @ keys) ** 2) for i in range(features))
        assert (moment == pytest.approx(expected, rel=1e-9)) == same


def test_two_equal_sources_see_their_closed_form():
    """Two equal sources at cosine c see (1 - c)^2 / 2; over uniform keys E c^2 = 1 / N gives (1 + 1 / N) / 2."""
    for c in (-0.4, 0.0, 0.3):
        assert gram_share([2.0, 2.0], [[1, c], [c, 1]]) == pytest.approx((1 - c) ** 2 / 2)
    for features in (16, 32, 100):
        low, high = enclosure((2.0, 2.0), features)
        assert low <= (1 + 1 / features) / 2 <= high and high - low < 1e-9


def _two_keys(r1, r2, features):
    """The two-key closed form (answer (27)): lambda^2 / 2 E[(1 - Z)(1 + lambda Z) / (1 - lambda^2 Z)], Z = c^2 ~
    Beta(1/2, (N - 1)/2), by scipy's adaptive quadrature (an independent evaluation, not a certified one)."""
    from scipy import integrate, special
    lam = 2 * r1 * r2 / (r1 * r1 + r2 * r2)
    a, b = 0.5, (features - 1) / 2
    density = lambda z: z ** (a - 1) * (1 - z) ** (b - 1) / special.beta(a, b)
    value, _ = integrate.quad(lambda z: density(z) * (1 - z) * (1 + lam * z) / (1 - lam * lam * z), 0, 1, limit=200)
    return lam * lam / 2 * value


def test_unequal_keys_cross_the_orthogonal_value():
    """r = sqrt 7 +- 1 (lambda = 3/4): the share sits above the orthogonal 9/32 at N = 12 (by more than 1/384 of it,
    the answer's proved margin) and matches the two-key closed form, so 1 - sum r^4 / A^2 bounds it on neither side."""
    r = (math.sqrt(7) + 1, math.sqrt(7) - 1)
    for features in (12, 24, 64):
        assert key_share(r, features) == pytest.approx(_two_keys(*r, features), rel=1e-8)
    assert key_share(r, 12) > 9 / 32 * 385 / 384


@pytest.mark.parametrize("rms, features, share", [((1.0, 2.0, 3.0), 9, 0.556420869514778564),
                                                   ((1.0, 0.3, 0.7, 0.2), 12, 0.588173536760972156)])
def test_unequal_sources_match_their_high_precision_values(rms, features, share):
    """Formulas (2) and (4) evaluated by mpmath at 30 digits with its Bessel J (the review's probe, independent of the
    certified quadrature): a narrow enclosure holds them."""
    low, high = enclosure(rms, features)
    assert low <= share <= high and high - low <= 1e-8


@pytest.mark.parametrize("rms", [(1.0, 2.0, 3.0), (1.0, 0.31, 0.31, 0.31, 0.15), (1.0,) * 6])
def test_the_share_follows_its_one_over_n_expansion(rms):
    """1 - d + c_1 / N within the refereed remainder 138 b^2 / N^2 (answer (13), its constant corrected)."""
    a = np.asarray(rms) / math.sqrt(sum(x * x for x in rms))
    b, q, d, e = a.sum(), (a ** 3).sum(), (a ** 4).sum(), (a ** 6).sum()
    c1 = b * b - 2 - 2 * b * q + 5 * d + 2 * q * q + 2 * d * d - 6 * e
    for features in (64, 256):
        assert abs(key_share(rms, features) - (1 - d + c1 / features)) <= 138 * b * b / features ** 2


@pytest.mark.parametrize("rms, features", [([1.0] * 17, 16), ([1.0, 2.0, 3.0], 9)])
def test_the_share_matches_sampled_keys(rms, features):
    """17 equal sources over 16 features (no orthogonal keys exist) and three unequal ones: the exact share against
    `gram_share` over sampled uniform keys (seed 0, 4000 draws), within the draws' band."""
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(4000):
        v = rng.standard_normal((len(rms), features))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        draws.append(gram_share(rms, v @ v.T))
    assert abs(np.mean(draws) - key_share(rms, features)) <= bands.mean(np.array(draws))


def test_too_few_features_are_refused():
    """Two sources over 3 features: the integrand's tail bound decays too slowly to enclose the share."""
    with pytest.raises(DerivationError, match="tail bound"):
        key_share([1.0, 1.0], 3)
