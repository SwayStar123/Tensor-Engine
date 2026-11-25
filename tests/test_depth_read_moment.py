"""`depth_read.key_share`: the share of its sources' mean square a depth read's query gradient sees."""
import numpy as np
import pytest

from tensor_engine.primitives.depth_read import SHARE_TOLERANCE, key_share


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


def test_two_equal_sources_see_one_plus_one_over_n():
    """Two equal sources at cosine c: the share is (1 - c)^2 / 2 exactly, whose mean over spherical keys
    (E c^2 = 1 / N) is (1 + 1 / N) / 2: `key_share`'s within its quadrature's tolerance; the orthogonal keys' is 1 / 2."""
    for c in (-0.4, 0.0, 0.3):
        assert gram_share([2.0, 2.0], [[1, c], [c, 1]]) == pytest.approx((1 - c) ** 2 / 2)
    for features in (8, 32):
        assert key_share([2.0, 2.0], features) == pytest.approx((1 + 1 / features) / 2, rel=4 * SHARE_TOLERANCE)
        assert key_share([2.0, 2.0], features, cosines=False) == pytest.approx(0.5)


@pytest.mark.parametrize("rms, features", [([1.0, 0.6, 0.3, 0.3], 32), ([1.0] + [0.1] * 16, 32), ([1.0] * 9, 32),
                                           ([1.0] * 12, 8), ([1.0] + [0.2] * 40, 16)])
def test_the_share_is_the_mean_of_the_gram_share_over_spherical_keys(rms, features):
    """`key_share` against `gram_share` at independently sampled spherical keys, within both standard errors, up to
    and past n = N; the orthogonal keys' value is not (n / N from 1/8 to 2.6)."""
    rng = np.random.default_rng(1)
    norms = np.asarray(rms) * np.sqrt(features)
    samples = [gram_share(rms, (v := spherical(rng, rms, features)) @ v.T / np.outer(norms, norms))
               for _ in range(4000)]
    sampled, se = np.mean(samples), np.std(samples, ddof=1) / np.sqrt(len(samples))
    band = 4 * (se + SHARE_TOLERANCE * sampled)
    assert abs(key_share(rms, features) - sampled) <= band
    assert abs(key_share(rms, features, cosines=False) - sampled) > band
