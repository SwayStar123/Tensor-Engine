"""effective_positions: P300 (8)'s P_eff from a declared law, checked against closed forms and seeded Gaussian
draws; only a user's declaration is marked declared."""
import math

import numpy as np
import pytest

from tensor_engine import effective_positions as ep
from tests import bands


def _two_mode(lam1, lam2):
    """E[(l1^2 X + l2^2 Y)/(l1 X + l2 Y)], X, Y iid chi^2_1: l1 + l2 - sqrt(l1 l2) (E X/(X + kY) = 1/(1 + sqrt k))."""
    return lam1 + lam2 - math.sqrt(lam1 * lam2)


def test_gaussian_two_uses_at_half():
    """P300 (8): two unit-variance uses at correlation 1/2, isotropic cotangents: 0.566987..., the trace ratio 0.625."""
    r = ep.gaussian([[1, 0.5], [0.5, 1]])
    assert r.inverse == pytest.approx(_two_mode(1.5, 0.5) / 2, rel=1e-12, abs=0)
    assert r.inverse == pytest.approx(0.566987298107780, rel=1e-12, abs=0)
    s = np.array([[1, 0.5], [0.5, 1]])
    assert np.trace(s @ s) / np.trace(s) / 2 == 0.625 > r.inverse


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.9])
def test_gaussian_general_covariance_two_modes(rho):
    """Declared Gamma: in L = Gamma^1/2 S Gamma^1/2's eigenbasis E[Z'JZ/Z'LZ] = sum_i J_ii / (l_i + sqrt(l1 l2))."""
    s = np.array([[1.0, rho], [rho, 1.0]])
    gamma = np.array([[2.0, -0.6], [-0.6, 0.5]])
    lam, u = np.linalg.eigh(gamma)
    root = (u * np.sqrt(lam)) @ u.T
    lam_l, v = np.linalg.eigh(root @ s @ root)
    j = np.diag(v.T @ root @ s @ s @ root @ v)
    expected = sum(j[i] / (lam_l[i] + math.sqrt(lam_l[0] * lam_l[1])) for i in range(2)) / 2
    assert ep.gaussian(s, gamma).inverse == pytest.approx(expected, rel=1e-12, abs=0)


def test_from_kernels_population_matches_quadrature():
    """Population S with N(0, I) cotangent rows: the row mean estimates gaussian(S); seeded draw, its t band."""
    rng = np.random.default_rng(0)
    s = np.kron(np.eye(4), 0.6 * np.eye(4) + 0.4)
    d = rng.normal(size=(16, 20000))
    sd = s @ d
    ratios = (sd ** 2).sum(0) / (d * sd).sum(0) / np.trace(s)
    r = ep.from_kernels(s, d)
    assert r.inverse == pytest.approx(ratios.mean(), rel=1e-12, abs=0)
    assert abs(r.inverse - ep.gaussian(s).inverse) < bands.mean(ratios)


def test_from_kernels_sample_gram_correction():
    """n = 4 Gaussian coordinates: the corrected formula (plug - 1/n)/(1 - 1/n), averaged over all 4000 seeded Grams
    (those below the 1/n floor included, which `from_kernels` refuses), matches the population value within its t band
    (the ratio's unremoved sample-trace bias is below one here); `from_kernels` returns it on the others; the
    ratio-of-expectations correction (plug - 1/n)/(1 + 1/n) misses by over 20."""
    rng = np.random.default_rng(1)
    t, n, draws = 64, 4, 4000
    sigma = np.kron(np.eye(8), 0.7 * np.eye(8) + 0.3)
    d = rng.normal(size=(t, 16))
    population = ep.from_kernels(sigma, d).inverse
    chol = np.linalg.cholesky(sigma)
    corrected, plug, refused = [], [], 0
    for _ in range(draws):
        x = chol @ rng.normal(size=(t, n))
        gram = x @ x.T / n
        plug.append(ep.from_kernels(gram, d).inverse)
        corrected.append((plug[-1] - 1 / n) / (1 - 1 / n))
        if corrected[-1] > 0:
            r = ep.from_kernels(gram, d, coordinates=n)
            assert r.inverse == pytest.approx(corrected[-1], rel=1e-12) and r.error is None    # one draw's estimate
        else:       # noise below the 1/n floor determines no P_eff
            with pytest.raises(ValueError, match="floor"):
                ep.from_kernels(gram, d, coordinates=n)
            refused += 1
    assert 0 < refused < draws / 2
    corrected = np.array(corrected)
    se = corrected.std(ddof=1) / math.sqrt(draws)
    assert abs(corrected.mean() - population) < bands.mean(corrected)
    assert abs((np.mean(plug) - 1 / n) / (1 + 1 / n) - population) > 20 * se


def test_declared():
    r = ep.declared(170.5, "Llama probe token law (P161)")
    assert r.value == pytest.approx(170.5) and "Llama probe" in r.stated[0].statement
    assert ep.declared(math.inf, "no overlap").inverse == 0 and ep.declared(math.inf, "no overlap").value == math.inf
    assert ep.declared(1, "rank one").inverse == 1


@pytest.mark.parametrize("call", [
    lambda: ep.declared(0.5, "law"),
    lambda: ep.declared(True, "law"),
    lambda: ep.declared(math.nan, "law"),
    lambda: ep.declared(10.0, " "),
    lambda: ep.from_kernels(np.eye(3), np.ones((4, 2))),
    lambda: ep.from_kernels(np.eye(3), np.zeros((3, 2))),
    lambda: ep.from_kernels(np.eye(3), np.ones((3, 2)), coordinates=1),
    lambda: ep.from_kernels(np.eye(4), np.ones((4, 2)), coordinates=4),     # the plug-in at its 1/n floor
    lambda: ep.from_kernels([[1.0, 2.0], [0.0, 1.0]], np.ones((2, 1))),
    lambda: ep.gaussian(np.eye(2), [[1.0, 0.0], [0.0, -1.0]]),
    lambda: ep.gaussian(np.zeros((2, 2))),
    lambda: ep.EffectivePositions(1.5, (ep.SIGN_LAW,)),
    lambda: ep.EffectivePositions(0.5, ()),
    lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), None),                   # certified needs its error estimate
    lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), moving=0.0),
])
def test_rejects(call):
    with pytest.raises(ValueError):
        call()


def test_only_a_users_declaration_is_declared_and_carries_a_use_bound_as_declared():
    """`declared` marks its P_eff declared (the only one `finite_width` places a meeting from) and bounded only as
    declared; a Gaussian or kernel law is neither."""
    assert ep.declared(5.0, "law").declared and ep.declared(5.0, "law", bounded=True).bounded
    computed = (ep.gaussian(np.eye(2)), ep.from_kernels(np.eye(2), np.eye(2)))
    assert not any(p.declared or p.bounded for p in computed) and not ep.declared(5.0, "law").bounded


def test_from_kernels_counts_still_rows():
    """A cotangent row with d'Sd = 0 (on S's null space) has a zero gradient: it is left out of the mean and counted as
    still (`EffectivePositions.moving`)."""
    s = np.array([[1.0, 1.0], [1.0, 1.0]])
    moving = ep.from_kernels(s, np.array([[1.0], [0.3]]))
    both = ep.from_kernels(s, np.array([[1.0, 1.0], [0.3, -1.0]]))
    assert (moving.moving, both.moving) == (1.0, 0.5) and both.inverse == moving.inverse == pytest.approx(1.0)


