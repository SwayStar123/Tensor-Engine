"""`depth_read.key_share`: the share of its sources' mean square a depth read's query gradient sees."""
import numpy as np
import pytest

from tensor_engine.errors import DerivationError
from tensor_engine.primitives.depth_read import key_share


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


def test_two_equal_sources_see_one_half_at_orthogonal_keys():
    """Two equal sources at cosine c: the share is (1 - c)^2 / 2 exactly; the orthogonal keys' (c = 0) is 1 / 2, as
    `key_share`'s."""
    for c in (-0.4, 0.0, 0.3):
        assert gram_share([2.0, 2.0], [[1, c], [c, 1]]) == pytest.approx((1 - c) ** 2 / 2)
    assert key_share([2.0, 2.0], 4) == pytest.approx(0.5)


@pytest.mark.parametrize("rms", [[1.0, 0.6, 0.3, 0.3], [1.0] + [0.1] * 16, [1.0] * 9, [3.0]])
def test_the_share_is_the_gram_share_at_the_identity(rms):
    """`key_share` is `gram_share` at orthogonal keys (the identity's cosines); one source has none."""
    assert key_share(rms, 32) == pytest.approx(gram_share(rms, np.eye(len(rms))), abs=1e-15)


def test_more_sources_than_features_are_refused_orthogonal():
    """Orthogonal keys need sources <= features: 17 sources over 16 features cannot have them."""
    assert key_share([1.0] * 16, 16) == pytest.approx(1 - 1 / 16)
    with pytest.raises(DerivationError, match="orthogonal keys"):
        key_share([1.0] * 17, 16)
