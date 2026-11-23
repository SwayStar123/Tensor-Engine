"""effective_positions: P300 (8)'s P_eff from a declared law, checked against closed forms, an independent quadrature
over exhaustively enumerated id assignments, its own certified bracket and a seeded Gaussian draw."""
import itertools
import math
from collections import Counter

import mpmath as mp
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


def _partitions(n, largest=None):
    if n == 0:
        yield ()
        return
    for k in range(min(n, largest or n), 0, -1):
        for rest in _partitions(n - k, k):
            yield (k,) + rest


def _uniform_by_partitions(total, vocab):
    """1/P_eff for uniform ids by enumerating occupancy partitions, each ratio by mpmath's quadrature."""
    mp.mp.dps = 20
    acc = mp.mpf(0)
    for parts in _partitions(total):
        if len(parts) > vocab:
            continue
        orders = math.factorial(total)
        for x in parts:
            orders //= math.factorial(x)
        ways = math.factorial(vocab) // math.factorial(vocab - len(parts))
        for m in Counter(parts).values():
            ways //= math.factorial(m)
        c = [mp.mpf(x) for x in parts]
        ratio = c[0] if len(c) == 1 else mp.quad(
            lambda t: sum(x * x / (1 + 2 * t * x) for x in c) * mp.fprod((1 + 2 * t * x) ** -0.5 for x in c),
            [0, 0.01, 0.1, 1, 10, 100, mp.inf])
        acc += mp.mpf(orders * ways) / mp.mpf(vocab) ** total * ratio
    return float(acc / total)


def _method(result):
    return result.stated[-1].statement


def test_gaussian_two_uses_at_half():
    """P300 (8): two unit-variance uses at correlation 1/2, isotropic cotangents: 0.566987..., the trace ratio 0.625."""
    r = ep.gaussian([[1, 0.5], [0.5, 1]])
    assert r.inverse == pytest.approx(_two_mode(1.5, 0.5) / 2, rel=1e-12, abs=0)
    assert r.inverse == pytest.approx(0.566987298107780, rel=1e-12, abs=0)
    s = np.array([[1, 0.5], [0.5, 1]])
    assert np.trace(s @ s) / np.trace(s) / 2 == 0.625 > r.inverse


def test_gaussian_rank_deficiency_within_its_error():
    """Rank-one S (every use the same input) has P_eff = 1; rank-one Gamma = b b' makes d'S^2d/d'Sd the constant
    b'S^2b/b'Sb. Rounding eigenvalues of S or Gamma must not move the value beyond its reported error."""
    r = ep.gaussian(np.ones((5, 5)))
    assert abs(r.inverse - 1) <= r.error < 1e-14
    rng = np.random.default_rng(5)
    a = rng.normal(size=(6, 6))
    s = a @ a.T / 6
    b = rng.normal(size=6)
    r = ep.gaussian(s, np.outer(b, b))
    exact = b @ s @ s @ b / (b @ s @ b) / np.trace(s)
    assert abs(r.inverse - exact) <= r.error + 4 * np.finfo(float).eps < 1e-14


def test_gaussian_is_scale_invariant():
    """1/P_eff is invariant under S -> aS and Gamma -> bGamma, down to the smallest and up to the largest floats."""
    rng = np.random.default_rng(5)
    a, b = rng.normal(size=(2, 6, 6))
    s, gamma = a @ a.T / 6, b @ b.T
    base = ep.gaussian(s, gamma)
    for scale in (1e-300, 1e-200, 1e200, 1e300):
        r = ep.gaussian(scale * s, gamma / scale)
        assert r.inverse == pytest.approx(base.inverse, rel=1e-13, abs=0) and r.error < 1e-14


def test_gaussian_isotropic_bounds_p_eff_by_the_uses():
    """Gamma proportional to I: d'S^2d/d'Sd >= d'Sd/d'd (Cauchy-Schwarz), whose mean over isotropic d is tr S/T, so
    P_eff <= T, and `bounded` says so; a declared non-isotropic Gamma can exceed T (P_eff = 8 at T = 2 here)."""
    rng = np.random.default_rng(2)
    a = rng.normal(size=(6, 3))
    s = a @ a.T
    for law in (ep.gaussian(s), ep.gaussian(s, 3.5 * np.eye(6))):
        assert law.bounded and law.value <= 6
    v = np.array([1.0, -1.0]) / math.sqrt(2)
    wide = ep.gaussian([[1, 0.75], [0.75, 1]], np.outer(v, v))
    assert not wide.bounded and wide.value == pytest.approx(8, rel=1e-10)


def test_estimated_error_widens_the_span():
    """A positive error estimate is not exactness: the span is the value +- its error (clipped to [0, 1])."""
    r = ep.gaussian(np.eye(40))
    assert r.error > 0 and r.span == (r.inverse - r.error, r.inverse + r.error)
    assert ep.declared(50.0, "law").span == (1 / 50, 1 / 50)
    assert ep.EffectivePositions(0.999, (ep.SIGN_LAW,), 0.01).span == (0.989, 1.0)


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


def test_collisions_partition_enumeration():
    """T = 12 over 256 uniform ids: every occupancy partition, each ratio by mpmath (independent of the module)."""
    r = ep.collisions(2, 6, vocab=256)
    assert _method(r).startswith("exact")
    assert r.inverse == pytest.approx(_uniform_by_partitions(12, 256), rel=1e-12, abs=0)


def test_collisions_bracket_contains_exact():
    for batch, seq, vocab in itertools.product((1, 2, 4), (2, 3, 8, 32), (2, 16, 256, 10_000)):
        r = ep.collisions(batch, seq, vocab=vocab)
        assert _method(r).startswith("exact") and not r.approximate
        assert r.span == (r.inverse - r.error, r.inverse + r.error)
        lower, upper = r.bracket
        assert r.error < 2e-9 * r.inverse
        assert lower - r.error <= r.inverse <= upper + r.error, (batch, seq, vocab)
    zipf = np.array([1 / (i + 1) for i in range(64)])
    r = ep.collisions(2, 16, list(zipf / zipf.sum()))
    assert r.bracket[0] - r.error <= r.inverse <= r.bracket[1] + r.error


def test_collisions_diagnosis_block_monte_carlo():
    """T = 128, V = 256: 1/P_eff = (1/T) E[sum c^2 Z^2 / sum c Z^2] over seeded multinomial counts and chi^2_1 draws.
    40000 draws give se ~ 6e-6 on 1/P_eff: the exact value lies within 4 se, the trace ratio 1/T + (1 - 1/T)/V
    (P_eff 85.556) and the diagnosis' 1/T + 1/V (85.33) are rejected by over 3 se."""
    r = ep.collisions(8, 16, vocab=256)
    rng = np.random.default_rng(0)
    c = rng.multinomial(128, np.full(256, 1 / 256), size=40000).astype(float)
    z2 = rng.chisquare(1, size=c.shape)
    draws = (c * c * z2).sum(1) / (c * z2).sum(1) / 128
    mean, se = draws.mean(), draws.std() / math.sqrt(draws.size)
    assert abs(r.inverse - mean) < 4 * se
    for rival in (1 / 128 + (1 - 1 / 128) / 256, 1 / 128 + 1 / 256):
        assert abs(rival - mean) > 3 * se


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


def test_numpy_scalars_are_numbers():
    assert ep.declared(np.float32(4.0), "law").value == ep.declared(np.int64(4), "law").value == 4
    assert ep.collisions(np.int64(2), np.int32(4), vocab=np.int64(8)).inverse == ep.collisions(2, 4, vocab=8).inverse
    assert ep.from_kernels(np.eye(2), np.eye(2), coordinates=np.int64(4)).moving == 1


@pytest.mark.parametrize("call,match", [
    (lambda: ep.declared(0.5, "law"), "a declared count is a number >= 1"),
    (lambda: ep.declared(True, "law"), "a declared count is a number >= 1"),
    (lambda: ep.declared("5", "law"), "a declared count is a number >= 1"),
    (lambda: ep.declared(math.nan, "law"), "a declared count is a number >= 1"),
    (lambda: ep.declared(10.0, " "), "needs the law it was derived under"),
    (lambda: ep.collisions(0, 4, vocab=8), "batch = 0 must be a positive int"),
    (lambda: ep.collisions(2, 4.0, vocab=8), "seq_len = 4.0 must be a positive int"),
    (lambda: ep.collisions(2, 4), "give exactly one of tokens"),
    (lambda: ep.collisions(2, 4, [0.5, 0.5], vocab=2), "give exactly one of tokens"),
    (lambda: ep.collisions(2, 4, [0.6, 0.6]), "must be a probability vector"),
    (lambda: ep.collisions(2, 4, [1.5, -0.5]), "must be a probability vector"),
    (lambda: ep.collisions(2, 4, vocab=0), "vocab = 0 must be a positive int"),
    (lambda: ep.collisions(2, 4, vocab=True), "vocab = True must be a positive int"),
    (lambda: ep.from_kernels(np.eye(3), np.ones((4, 2))), r"cotangents \(4, 2\) must be finite and T x m, T = 3"),
    (lambda: ep.from_kernels(np.eye(3), np.zeros((3, 2))), "no row moves"),
    (lambda: ep.from_kernels(np.eye(3), np.ones((3, 2)), coordinates=1), "coordinate count is an int >= 2"),
    (lambda: ep.from_kernels(np.eye(4), np.ones((4, 2)), coordinates=4), "at or below its 1/n floor"),
    (lambda: ep.from_kernels([[1.0, 2.0], [0.0, 1.0]], np.ones((2, 1))), "gram is not symmetric"),
    (lambda: ep.from_kernels([[1.0, 2.0], [2.0, 1.0]], np.ones((2, 1))), "gram is not positive semidefinite"),
    (lambda: ep.gaussian(np.eye(2), [[1.0, 0.0], [0.0, -1.0]]), "cotangent covariance is not positive semidefinite"),
    (lambda: ep.gaussian(np.eye(2), np.eye(3)), "cotangent covariance is 3 x 3, not T x T, T = 2"),
    (lambda: ep.gaussian(np.zeros((2, 2))), "gram is zero"),
    (lambda: ep.gaussian(3.0), r"gram \(\) must be a finite nonempty square matrix"),
    (lambda: ep.gaussian(np.diag([1.0, 0.0]), np.diag([0.0, 1.0])), "the summed gradient has no variance"),
    (lambda: ep.EffectivePositions(1.5, (ep.SIGN_LAW,)), "is not in \\[0, 1\\]"),
    (lambda: ep.EffectivePositions(0.5, ()), "needs the `Stated` law"),
    (lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), approximate=True), "a bracket.s midpoint: it needs the bracket"),
    (lambda: ep.EffectivePositions(0.5, (ep.SIGN_LAW,), moving=0.0), "moving row share 0.0 is not in"),
])
def test_rejects(call, match):
    with pytest.raises(ValueError, match=match):
        call()


def test_only_the_collision_law_carries_a_scope_and_a_use_bound():
    """A declared or kernel P_eff applies wherever it is given; a collision P_eff is scoped to its id count and T
    (`IdScope`; graph-level reads: `tests/test_finite_width.py`) and establishes P_eff <= T, which a kernel law or a
    Gaussian one with non-isotropic cotangents does not, and a declared one only as declared."""
    assert ep.declared(50.0, "a test's declared P_eff").misses(None, None, {}) is None
    assert ep.from_kernels(np.eye(4), np.ones((4, 2))).misses(None, None, {}) is None
    assert ep.collisions(2, 4, vocab=8).scope == ep.IdScope(8, 8)
    assert ep.collisions(2, 4, [0.5, 0.5, 0.0]).scope == ep.IdScope(3, 8)
    assert ep.collisions(2, 4, vocab=8).bounded and ep.declared(5.0, "law", bounded=True).bounded
    unbounded = (ep.declared(5.0, "law"), ep.gaussian(np.eye(2), np.diag([1.0, 2.0])),
                 ep.from_kernels(np.eye(2), np.eye(2)))
    assert not any(p.bounded for p in unbounded)


def test_from_kernels_counts_still_rows():
    """A cotangent row with d'Sd = 0 (on S's null space) has a zero gradient: it is left out of the mean and counted as
    still (`EffectivePositions.moving`)."""
    s = np.array([[1.0, 1.0], [1.0, 1.0]])
    moving = ep.from_kernels(s, np.array([[1.0], [0.3]]))
    both = ep.from_kernels(s, np.array([[1.0, 1.0], [0.3, -1.0]]))
    assert (moving.moving, both.moving) == (1.0, 0.5) and both.inverse == moving.inverse == pytest.approx(1.0)


def test_from_kernels_rows_on_the_null_space_within_rounding_are_still():
    """Rank-3 8 x 8 Gram, 4 cotangent rows in its null space (QR-computed, not exactly representable: d'Sd is rounding,
    not 0): half the rows move, and the value is the moving rows' alone."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        a = rng.normal(size=(8, 3))
        null = np.linalg.qr(np.concatenate([a, rng.normal(size=(8, 5))], 1))[0][:, 3:]
        d = np.concatenate([rng.normal(size=(8, 4)), null @ rng.normal(size=(5, 4))], 1)
        r = ep.from_kernels(a @ a.T, d)
        assert r.moving == 0.5
        assert r.inverse == pytest.approx(ep.from_kernels(a @ a.T, d[:, :4]).inverse, rel=1e-12, abs=0)


def test_psi_against_mpmath_on_both_sides_of_its_switch():
    """E[Z^2/(Z^2 + beta)]: the erfcx closed form below 200, the cut alternating series from 200 on."""
    mp.mp.dps = 30
    betas = [1e-8, 0.3, 5.0, 150.0, 199.999, 200.0, 200.001, 250.0, 1e4, 1e9]
    got = ep._psi(np.array(betas))
    for beta, value in zip(betas, got):
        exact = mp.quad(lambda z: z * z / (z * z + beta) * mp.npdf(z), [-mp.inf, -1, 0, 1, mp.inf])
        assert value == pytest.approx(float(exact), rel=1e-13, abs=0), beta


def test_laplace_stops_at_right_with_its_tail_in_the_error():
    """a(t) = (1 + t)^-1.01 (completely monotone, integral 100) never meets the TAIL test before RIGHT: the nodes stop
    there, finite, and the reported error (holding the tail bound (1 + t)^-0.01 / 0.01 there) covers the shortfall."""
    last = []

    def evaluate(t):
        last.append(t[-1])
        return (1 + t) ** -1.01, (1 + t) ** -0.01 / 0.01
    total, error = ep._laplace(evaluate, 1.0, 1.0)
    assert math.isfinite(last[-1]) and math.log(last[-1]) <= ep.RIGHT
    assert math.log(last[-1]) > ep.RIGHT - ep.STEP * ep.CHUNK
    assert abs(total - 100) <= error and error >= (1 + last[-1]) ** -0.01 / 0.01


def test_collision_read_states_its_width_limit_premise():
    """The collision expectation is exact under the id law, but a read behind a norm has non-Gaussian (sphere)
    coordinates at finite fan-in. Seeded sign-step draws, T = 16 over 8 ids, n = 16: A^2 matches
    n(1 + (2/pi)(n - 1)/P_eff) within 4 se for a raw Gaussian table and misses by over 10 se for an RMS-normed one,
    and the stated read says so, per case the premise a covered read states (`EffectivePositions.at`)."""
    r = ep.collisions(1, 16, vocab=8)
    t, vocab, n = 16, 8, 16
    law = n * (1 + 2 / math.pi * (n - 1) * r.inverse)
    rng = np.random.default_rng(11)
    ids = rng.integers(0, vocab, size=(20000, t))
    table = rng.normal(size=(20000, vocab, n))
    d = rng.normal(size=(20000, t))
    for normed, inside in ((False, True), (True, False)):
        e = table / np.sqrt((table ** 2).mean(-1, keepdims=True)) if normed else table
        x = np.take_along_axis(e, ids[:, :, None], axis=1)
        u = np.sign(np.einsum("ct,ctn->cn", d, x))
        draws = (np.einsum("cn,ctn->ct", u, x) ** 2).mean(1)
        z = (draws.mean() - law) / (draws.std() / math.sqrt(draws.size))
        assert (abs(z) < 4) if inside else (z < -10), (normed, z)
    read = next(s.statement for s in r.stated if s.name == "token-collision read")
    assert "exact where the read's input copies the table's entries" in read
    assert "width-limit approximation, off by O(1/fan-in), behind a norm" in read
    assert "_lookup" not in read
    assert ep.COPIED_READ.statement.endswith("its Gaussian-coordinate premise is exact")
    assert ep.LIMIT_READ.statement.endswith("its Gaussian-coordinate premise is an approximation, off by O(1/fan-in)")
