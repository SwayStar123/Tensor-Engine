"""effective_positions: P300 (8)'s P_eff from a declared law, checked against closed forms, an independent quadrature
over exhaustively enumerated id assignments, its own certified bracket and a seeded Gaussian draw."""
import itertools
import math

import numpy as np
import pytest
from scipy.integrate import quad

from tensor_engine import effective_positions as ep
from tensor_engine.assumptions import INDEPENDENT_TOKENS


def _two_mode(lam1, lam2):
    """E[(l1^2 X + l2^2 Y)/(l1 X + l2 Y)], X, Y iid chi^2_1: l1 + l2 - sqrt(l1 l2) (E X/(X + kY) = 1/(1 + sqrt k))."""
    return lam1 + lam2 - math.sqrt(lam1 * lam2)


def _block_ratio(counts):
    """E[sum c^2 Z^2 / sum c Z^2] for blocks of sizes ``counts``, by scipy's adaptive quadrature of the Laplace
    integrand (independent of the module's trapezoid)."""
    c = np.array([x for x in counts if x > 0], dtype=float)
    if len(c) == 1:
        return c[0]

    def integrand(t):
        q = 1 + 2 * t * c
        return float((c ** 2 / q).sum() * np.prod(q ** -0.5))
    return quad(integrand, 0, 1, epsabs=0, epsrel=1e-13, limit=200)[0] + \
        quad(integrand, 1, np.inf, epsabs=0, epsrel=1e-13, limit=200)[0]


def _brute(total, probs):
    """1/P_eff by enumerating all id assignments of ``total`` uses."""
    acc = 0.0
    for ids in itertools.product(range(len(probs)), repeat=total):
        weight = math.prod(probs[i] for i in ids)
        acc += weight * _block_ratio(np.bincount(ids, minlength=len(probs)))
    return acc / total


def _method(result):
    return result.stated[-1].statement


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


def test_collisions_three_uses_closed_form():
    """T = 3 uniform ids: counts (3), (2, 1), (1, 1, 1) have ratios 3, 3 - sqrt 2, 1 (two-mode closed form)."""
    for vocab in (2, 3, 7):
        expected = (3 + _two_mode(2, 1) * 3 * (vocab - 1) + (vocab - 1) * (vocab - 2)) / vocab ** 2 / 3
        r = ep.collisions(1, 3, vocab=vocab)
        assert r.inverse == pytest.approx(expected, rel=1e-12, abs=0)
        assert _method(r).startswith("exact")


@pytest.mark.parametrize("total,probs",
                         [(4, (0.5, 0.5)), (4, (1 / 3,) * 3), (5, (0.5, 0.3, 0.2)), (4, (0.7, 0.2, 0.1))])
def test_collisions_exhaustive(total, probs):
    """Exhaustive enumeration over id assignments, each conditional ratio by an independent quadrature."""
    r = ep.collisions(1, total, list(probs))
    assert r.inverse == pytest.approx(_brute(total, probs), rel=1e-10, abs=0)


def test_collisions_bracket_contains_exact():
    for batch, seq, vocab in itertools.product((1, 2, 4), (2, 3, 8, 32), (2, 16, 256, 10_000)):
        r = ep.collisions(batch, seq, vocab=vocab)
        assert _method(r).startswith("exact") and not r.approximate and r.span == (r.inverse, r.inverse)
        lower, upper = r.bracket
        assert r.error < 1e-7 * r.inverse
        assert lower - r.error <= r.inverse <= upper + r.error, (batch, seq, vocab)
        assert upper == pytest.approx(1 / (batch * seq) + (1 - 1 / (batch * seq)) / vocab, rel=1e-14, abs=0)
    zipf = np.array([1 / (i + 1) for i in range(64)])
    r = ep.collisions(2, 16, list(zipf / zipf.sum()))
    assert r.bracket[0] - r.error <= r.inverse <= r.bracket[1] + r.error


def test_collisions_diagnosis_block_zero():
    """T = 128, V = 256: the diagnosis' 1/(1/T + sum p^2) = 85.3 is below the trace ratio's count, which bounds the
    exact P_eff from below; the Jensen bound from above."""
    r = ep.collisions(8, 16, vocab=256)
    approx = 1 / (1 / 128 + 1 / 256)
    assert approx == pytest.approx(85.33, abs=0.01)
    assert approx < 1 / r.bracket[1] < r.value < 1 / r.bracket[0]
    assert r.value == pytest.approx(85.97, abs=0.01)


def test_collisions_limits_and_monotonicity():
    assert ep.collisions(1, 1, vocab=5).inverse == 1
    assert ep.collisions(2, 4, vocab=1).inverse == pytest.approx(1, rel=1e-12, abs=0)    # one id: rank one, P_eff = 1
    t = 32
    wide = ep.collisions(4, 8, vocab=10 ** 9)
    assert wide.value == pytest.approx(t, rel=t / 10 ** 9)         # V -> inf: no collisions, P_eff -> T
    values = [ep.collisions(b, 8, vocab=256).value for b in (1, 2, 4, 8, 16)]
    assert all(a < b for a, b in zip(values, values[1:]))           # more uses, more effective positions
    assert all(v < 8 * b for v, b in zip(values, (1, 2, 4, 8, 16)))  # but fewer than the uses
    by_vocab = [ep.collisions(4, 8, vocab=v).value for v in (4, 16, 64, 256)]
    assert all(a < b for a, b in zip(by_vocab, by_vocab[1:]))


def test_collisions_zipf_lowers_p_eff():
    zipf = np.array([1 / (i + 1) for i in range(64)])
    skewed = ep.collisions(4, 16, list(zipf / zipf.sum()))
    uniform = ep.collisions(4, 16, vocab=64)
    assert skewed.value < uniform.value
    assert "collision probability" in skewed.stated[1].statement


def test_collisions_demo_shape_bracket():
    """262,144 uses over 50,304 ids: beyond the exact budget, the bracket's midpoint, stated as an approximation."""
    r = ep.collisions(256, 1024, vocab=50304)
    lower, upper = r.bracket
    assert _method(r).startswith("approximation: the bracket's midpoint") and r.approximate and r.span == r.bracket
    assert r.inverse == (lower + upper) / 2 and r.error == (upper - lower) / 2
    assert (upper - lower) / upper < 1e-4
    assert 1 / upper == pytest.approx(1 / (1 / 262144 + (1 - 1 / 262144) / 50304), rel=1e-14, abs=0)
    assert INDEPENDENT_TOKENS in r.stated and ep.SIGN_LAW in r.stated


def test_from_kernels_population_matches_quadrature():
    """Population S with N(0, I) cotangent rows: the row mean estimates gaussian(S); seeded draw, 4 standard errors."""
    rng = np.random.default_rng(0)
    s = np.kron(np.eye(4), 0.6 * np.eye(4) + 0.4)
    d = rng.normal(size=(16, 20000))
    sd = s @ d
    ratios = (sd ** 2).sum(0) / (d * sd).sum(0) / np.trace(s)
    r = ep.from_kernels(s, d)
    assert r.inverse == pytest.approx(ratios.mean(), rel=1e-12, abs=0)
    assert abs(r.inverse - ep.gaussian(s).inverse) < 4 * ratios.std() / math.sqrt(ratios.size)


def test_from_kernels_sample_gram_correction():
    """n = 4 Gaussian coordinates: the corrected formula (plug - 1/n)/(1 - 1/n), averaged over all 4000 seeded Grams
    (those below the 1/n floor included, which `from_kernels` refuses), matches the population value within 4 standard
    errors (the ratio's unremoved sample-trace bias is below one here); `from_kernels` returns it on the others; the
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
    se = corrected.std() / math.sqrt(draws)
    assert abs(corrected.mean() - population) < 4 * se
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
    lambda: ep.collisions(0, 4, vocab=8),
    lambda: ep.collisions(2, 4),
    lambda: ep.collisions(2, 4, [0.5, 0.5], vocab=2),
    lambda: ep.collisions(2, 4, [0.6, 0.6]),
    lambda: ep.collisions(2, 4, [1.5, -0.5]),
    lambda: ep.collisions(2, 4, vocab=0),
    lambda: ep.from_kernels(np.eye(3), np.ones((4, 2))),
    lambda: ep.from_kernels(np.eye(3), np.zeros((3, 2))),
    lambda: ep.from_kernels(np.eye(3), np.ones((3, 2)), coordinates=1),
    lambda: ep.from_kernels(np.eye(4), np.ones((4, 2)), coordinates=4),     # the plug-in at its 1/n floor
    lambda: ep.from_kernels([[1.0, 2.0], [0.0, 1.0]], np.ones((2, 1))),
    lambda: ep.gaussian(np.eye(2), [[1.0, 0.0], [0.0, -1.0]]),
    lambda: ep.gaussian(np.zeros((2, 2))),
    lambda: ep.EffectivePositions(1.5, (ep.SIGN_LAW,)),
    lambda: ep.EffectivePositions(0.5, ()),
    lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), approximate=True),        # a midpoint needs its bracket
    lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), moving=0.0),
])
def test_rejects(call):
    with pytest.raises(ValueError):
        call()


def test_only_the_collision_law_carries_a_scope_and_a_use_bound():
    """A declared or kernel P_eff applies wherever it is given; a collision P_eff is scoped to its id count and T
    (`IdScope`; graph-level reads: `tests/test_finite_width.py`) and establishes P_eff <= T, which a Gaussian or kernel
    law does not, and a declared one only as declared."""
    assert ep.declared(50.0, "a test's declared P_eff").misses(None, None, {}) is None
    assert ep.from_kernels(np.eye(4), np.ones((4, 2))).misses(None, None, {}) is None
    assert ep.collisions(2, 4, vocab=8).scope == ep.IdScope(8, 8)
    assert ep.collisions(2, 4, [0.5, 0.5, 0.0]).scope == ep.IdScope(3, 8)
    assert ep.collisions(2, 4, vocab=8).bounded and ep.declared(5.0, "law", bounded=True).bounded
    unbounded = (ep.declared(5.0, "law"), ep.gaussian(np.eye(2)), ep.from_kernels(np.eye(2), np.eye(2)))
    assert not any(p.bounded for p in unbounded)


def test_from_kernels_counts_still_rows():
    """A cotangent row with d'Sd = 0 (on S's null space) has a zero gradient: it is left out of the mean and counted as
    still (`EffectivePositions.moving`)."""
    s = np.array([[1.0, 1.0], [1.0, 1.0]])
    moving = ep.from_kernels(s, np.array([[1.0], [0.3]]))
    both = ep.from_kernels(s, np.array([[1.0, 1.0], [0.3, -1.0]]))
    assert (moving.moving, both.moving) == (1.0, 0.5) and both.inverse == moving.inverse == pytest.approx(1.0)
