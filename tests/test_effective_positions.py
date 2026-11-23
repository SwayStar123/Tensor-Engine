"""effective_positions: P300 (8)'s P_eff from a declared law, checked against closed forms, an independent quadrature
over exhaustively enumerated id assignments, its own certified bracket and seeded draws (Gaussian cotangents, and
readout rows read at drawn targets for the shared-mean collision law)."""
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
    """A positive error estimate is not exactness: the span is the value +- its error (clipped to [0, 1]), an
    estimate's interval (not `certified`), clipped into a certified bracket (an isotropic law's 1/P_eff >= 1/T)."""
    r = ep.gaussian(np.eye(40), np.diag(np.arange(1.0, 41.0)))
    assert r.error > 0 and r.bracket is None and r.span == (r.inverse - r.error, r.inverse + r.error)
    assert not r.certified and ep.declared(50.0, "law").certified
    r = ep.gaussian(np.eye(40))
    assert r.inverse - r.error < 1 / 40 and r.span == (1 / 40, r.inverse + r.error)
    assert ep.declared(50.0, "law").span == (1 / 50, 1 / 50)
    assert ep.EffectivePositions(0.999, (ep.SIGN_LAW,), 0.01).span == (0.989, 1.0)


def test_only_a_span_end_at_a_bound_is_certified():
    """`bounds`: an end is a bound where an exact value or the bracket (else [0, 1]) puts it, never an estimate's end,
    even one whose error is below one ulp (its span a point)."""
    assert ep.gaussian(np.eye(40)).bounds == (True, False)
    assert ep.EffectivePositions(0.999, (ep.SIGN_LAW,), 0.01).bounds == (False, True)
    tiny = ep.collisions(1, 3, vocab=256)
    assert 0 < tiny.error and tiny.span[0] == tiny.span[1] and tiny.bounds == (False, False) and not tiny.certified
    point = ep.collisions(1, 2, vocab=256)       # T = 2: the bracket is a point
    assert point.error > 0 and point.span == point.bracket and point.certified


def test_an_estimate_is_read_at_its_bracket_and_refused_outside_it():
    """`estimated` (error unknown) keeps the bracket as its certified span; an estimate outside it is refused."""
    r = ep.gaussian(np.eye(40))
    q = r.estimated(1.5 / 40, ep.SIGN_LAW)
    assert q.span == r.bracket and q.certified and q.inverse == 1.5 / 40
    for outside in (0.5 / 40, 1.5):
        with pytest.raises(ValueError, match="outside the certified bracket"):
            r.estimated(outside, ep.SIGN_LAW)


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
        lower, upper = r.bracket
        assert r.span == tuple(np.clip((r.inverse - r.error, r.inverse + r.error), lower, upper))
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


def _zipf(size, power=1.0):
    weights = np.arange(1, size + 1) ** -float(power)
    return weights / weights.sum()


def _share(q):
    """rho of the targets' law q: the variance of the row's mean cotangent over its per-use variance."""
    return float(((q - 1 / q.size) ** 2).sum() / (1 - 1 / q.size))


def _shared_ratio(counts, rho):
    """E[sum c D^2 / sum D^2], D ~ N(0, (1 - rho) diag(c) + rho c c'), by scipy's quadrature of P300 (9) in the
    covariance's eigenbasis (independent of the module's series and of its rule over the mean)."""
    c = np.array([x for x in counts if x > 0], dtype=float)
    lam, u = np.linalg.eigh((1 - rho) * np.diag(c) + rho * np.outer(c, c))
    keep = lam > 1e-12 * lam[-1]
    lam, weight = lam[keep], np.einsum("vi,v,vi->i", u, c, u)[keep] * lam[keep]
    if len(lam) == 1:
        return weight[0] / lam[0]

    def integrand(t):
        q = 1 + 2 * t * lam
        return float((weight / q).sum() * np.prod(q ** -0.5))
    return sum(quad(integrand, a, b, epsabs=0, epsrel=1e-13, limit=400)[0]
               for a, b in ((0, 1e-2), (1e-2, 1), (1, 1e2), (1e2, np.inf)))


def _brute_shared(total, probs, rho):
    """1/P_eff under a shared cotangent mean by enumerating all id assignments of ``total`` uses."""
    acc = 0.0
    for ids in itertools.product(range(len(probs)), repeat=total):
        acc += math.prod(probs[i] for i in ids) * _shared_ratio(np.bincount(ids, minlength=len(probs)), rho)
    return acc / total


def _expectation_ratio(total, p, rho):
    """The ratio of expectations E[sum c D^2] / (T E[sum D^2]) under the same law (T1.4's closed form at finite T):
    ((1 - rho) E sum c^2 + rho E sum c^3) / (T ((1 - rho) T + rho E sum c^2))."""
    pairs, triples = total * (total - 1) * (p ** 2).sum(), total * (total - 1) * (total - 2) * (p ** 3).sum()
    return ((1 - rho) * (total + pairs) + rho * (total + 3 * pairs + triples)) / (
        total * ((1 - rho) * total + rho * (total + pairs)))


def _target_draws(total, p, q, draws, seed):
    """The token-level estimand per draw (T1.2 with Gaussian readout rows): ids i.i.d. from p, targets i.i.d. from q
    independent of them, a row's cotangent at a use its readout entry at the use's target, centred by the uniform
    prediction; sum_v c_v D_v^2 / (T sum_v D_v^2) of the row's per-id sums D."""
    rng = np.random.default_rng(seed)
    out = []
    for n in [2000] * (draws // 2000):
        ids, targets = rng.choice(p.size, size=(n, total), p=p), rng.choice(q.size, size=(n, total), p=q)
        readout = rng.standard_normal((n, q.size))
        cotangent = np.take_along_axis(readout - readout.mean(1, keepdims=True), targets, 1)
        rows = np.repeat(np.arange(n), total)
        c, d = np.zeros((2, n, p.size))
        np.add.at(c, (rows, ids.ravel()), 1.0)
        np.add.at(d, (rows, ids.ravel()), cotangent.ravel())
        out.append((c * d * d).sum(1) / (d * d).sum(1) / total)
    out = np.concatenate(out)
    return out.mean(), out.std() / math.sqrt(out.size)


def _gaussian_draws(total, p, rho, draws, seed):
    """The law's own model per draw: D_v = sqrt(rho) g c_v + sqrt((1 - rho) c_v) Z_v over multinomial counts."""
    rng = np.random.default_rng(seed)
    c = rng.multinomial(total, p, size=draws).astype(float)
    d = math.sqrt(rho) * rng.standard_normal((draws, 1)) * c + np.sqrt((1 - rho) * c) * rng.standard_normal(c.shape)
    out = (c * d * d).sum(1) / (d * d).sum(1) / total
    return out.mean(), out.std() / math.sqrt(draws)


def test_shared_mean_limits_are_identities():
    """rho = 0 (declared, or uniform targets) is `collisions` itself, value, error and bracket; rho = 1 the
    size-biased count E[sum c^3 / sum c^2] / T (enumerated); one use or one id gives 1 at any rho."""
    zipf = list(_zipf(16))
    plain = ep.collisions(4, 8, zipf)
    for same in (ep.collisions(4, 8, zipf, shared=0.0), ep.collisions(4, 8, zipf, targets=[1 / 7] * 7)):
        assert (same.inverse, same.error, same.bracket, same.approximate, same.scope) == (
            plain.inverse, plain.error, plain.bracket, plain.approximate, plain.scope)
    probs = (0.5, 0.3, 0.2)
    biased = sum(math.prod(probs[i] for i in ids) * (np.bincount(ids) ** 3).sum() / (np.bincount(ids) ** 2).sum()
                 for ids in itertools.product(range(3), repeat=5)) / 5
    assert ep.collisions(1, 5, list(probs), shared=1.0).inverse == pytest.approx(biased, rel=1e-12, abs=0)
    assert ep.collisions(1, 5, list(probs), targets=[1.0, 0.0]).inverse == pytest.approx(biased, rel=1e-12, abs=0)
    for rho in (0.3, 1.0):
        assert ep.collisions(1, 1, vocab=5, shared=rho).inverse == 1
        assert ep.collisions(2, 4, vocab=1, shared=rho).inverse == pytest.approx(1, rel=1e-9, abs=0)


@pytest.mark.parametrize("total,probs,rho", [(4, (0.5, 0.5), 0.3), (5, (0.5, 0.3, 0.2), 0.05),
                                             (4, (0.7, 0.2, 0.1), 0.9), (6, (0.6, 0.4), 0.5)])
def test_shared_mean_exhaustive(total, probs, rho):
    """Exhaustive enumeration over id assignments, each conditional ratio by an independent quadrature of the
    equicorrelated Gaussian law: the value within its estimated error and 1e-8."""
    r = ep.collisions(1, total, list(probs), shared=rho)
    assert _method(r).startswith("exact") and 0 < r.error < 1e-7 * r.inverse
    assert r.inverse == pytest.approx(_brute_shared(total, probs, rho), rel=1e-8, abs=0)


def test_the_targets_share_is_derived_from_their_law():
    """rho = sum (q - 1/K)^2 / (1 - 1/K): the row mean's variance over the per-use variance of Gaussian readout rows
    read at the targets (seeded draw: 4 se), 0 for uniform targets and 1 for one target; stated with its premise, a
    declared share without it."""
    q = _zipf(12, 1.2)
    rng = np.random.default_rng(0)
    readout = rng.standard_normal((200_000, q.size))
    row = readout - readout.mean(1, keepdims=True)
    mean_sq, use_sq = (row @ q) ** 2, (row ** 2) @ q
    ratio = mean_sq.mean() / use_sq.mean()
    se = (mean_sq - ratio * use_sq).std() / use_sq.mean() / math.sqrt(len(row))
    r = ep.collisions(2, 8, vocab=16, targets=list(q))
    (stated,) = (s for s in r.stated if s.name == "shared cotangent mean")
    assert f"rho = {_share(q):.6g}" in stated.statement and abs(_share(q) - ratio) < 4 * se
    assert ep.TARGET_MEAN in r.stated and INDEPENDENT_TOKENS in r.stated
    assert r.inverse == ep.collisions(2, 8, vocab=16, shared=_share(q)).inverse
    declared = ep.collisions(2, 8, vocab=16, shared=0.25)
    assert ep.TARGET_MEAN not in declared.stated and "rho = 0.25" in declared.stated[2].statement
    assert not any(s.name == "shared cotangent mean" for s in ep.collisions(2, 8, vocab=16).stated)
    assert "rho = 0 " in ep.collisions(2, 8, vocab=16, targets=[0.25] * 4).stated[2].statement
    assert "rho = 1 " in ep.collisions(2, 8, vocab=16, targets=[0.0, 1.0]).stated[2].statement


@pytest.mark.parametrize("batch,ids,classes", [(2, 16, 256), (4, 16, 256), (4, 32, 256)])
def test_shared_mean_law_against_the_target_draw_estimand(batch, ids, classes):
    """Executed oracle: Zipf ids, Zipf targets drawn independently of them, Gaussian readout rows, 200000 seeded draws
    (se about 1e-3 of 1/P_eff). The exact law lies within 4 se; the ratio of expectations and `collisions` without
    the shared mean (rho = 0) are each rejected by over 40 se, on opposite sides."""
    p, q = _zipf(ids), _zipf(classes)
    total = batch * 16
    r = ep.collisions(batch, 16, list(p), targets=list(q))
    assert _method(r).startswith("exact") and r.error < 1e-7 * r.inverse
    mean, se = _target_draws(total, p, q, 200_000, seed=batch)
    assert abs(r.inverse - mean) < 4 * se
    assert _expectation_ratio(total, p, _share(q)) - mean > 40 * se
    assert mean - ep.collisions(batch, 16, list(p)).inverse > 40 * se


def test_the_target_law_approximation_is_visible_where_targets_repeat():
    """8 classes of a Zipf(1.2) law (sum q^2 = 0.25, a row's noise variance spread by about 0.7 of its mean): the
    target-draw estimand leaves the law by over 4 se (`TARGET_MEAN` states the approximation; 200000 seeded draws), by
    under a tenth of what the shared mean moves, while the law's own Gaussian model is met within 4 se (400000)."""
    p, q = _zipf(16), _zipf(8, 1.2)
    r = ep.collisions(8, 16, list(p), targets=list(q))
    assert _method(r).startswith("exact")
    mean, se = _target_draws(128, p, q, 200_000, seed=0)
    moved = abs(ep.collisions(8, 16, list(p)).inverse - mean)
    assert 4 * se < abs(r.inverse - mean) < moved / 10
    own, own_se = _gaussian_draws(128, p, _share(q), 400_000, seed=0)
    assert abs(r.inverse - own) < 4 * own_se
    assert "approximation where targets repeat" in ep.TARGET_MEAN.statement


def test_shared_mean_bracket_contains_exact():
    """Jensen below and negative association above hold the exact value at every shape and share tried, for narrow
    and wide count windows (`SPAN`: the dominated binomials differ) and with every id read by its two moments
    (`LIGHT` above every share)."""
    rng = np.random.default_rng(1)
    informative = 0
    for span, light in itertools.product((1.0, 2.0, ep.SPAN), (ep.LIGHT, 5.0)):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(ep, "SPAN", span)
            patch.setattr(ep, "LIGHT", light)
            for _ in range(12):
                total = int(rng.integers(8, 64))
                p = rng.dirichlet(np.full(int(rng.integers(2, 12)), rng.choice([0.5, 1.0, 5.0, 50.0])))
                r = ep.collisions(1, total, list(p), shared=float(rng.choice([0.02, 0.2, 0.7, 1.0])))
                assert _method(r).startswith("exact") and r.error < 1e-7 * r.inverse
                lower, upper = r.bracket
                assert lower <= r.inverse + r.error and r.inverse - r.error <= upper, (span, light, total, p)
                informative += upper < 1
    assert informative >= 24            # the upper bound is not the trivial 1 throughout


def test_shared_mean_bracket_past_the_budget():
    """Past the exact budget (512 uses of 64 Zipf ids, rho of Zipf targets): the midpoint of a bracket that holds the
    law's own draws (40000 seeded, 4 se) and the target-draw estimand's, and excludes `collisions` without the shared
    mean. With the ids of under a thousandth of the uses read by two moments (1400 of 1403) the bracket holds the
    draws too (4000), its upper end above the all-windows one's (`LIGHT` = 0)."""
    p, q = _zipf(64), _zipf(64)
    r = ep.collisions(8, 64, list(p), targets=list(q))
    lower, upper = r.bracket
    assert _method(r).startswith("approximation: the bracket's midpoint") and r.approximate and r.span == r.bracket
    assert "upper negative association of the counts" in _method(r) and upper < 1
    for mean, se in (_gaussian_draws(512, p, _share(q), 40_000, seed=3), _target_draws(512, p, q, 40_000, seed=3)):
        assert lower < mean - 4 * se and mean + 4 * se < upper
    assert ep.collisions(8, 64, list(p)).bracket[1] < lower
    mixed = np.array([0.1] * 3 + [0.0005] * 1400)
    read = ep.collisions(4, 500, list(mixed), shared=0.2)
    mean, se = _gaussian_draws(2000, mixed, 0.2, 4000, seed=5)
    assert read.approximate and read.bracket[0] < mean - 4 * se and mean + 4 * se < read.bracket[1] < 1
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ep, "LIGHT", 0.0)
        windows = ep.collisions(4, 500, list(mixed), shared=0.2)
    assert windows.bracket[0] == read.bracket[0] and mean + 4 * se < windows.bracket[1] < read.bracket[1]


def test_shared_mean_p_eff_rises_then_falls_with_the_batch():
    """Zipf ids (16) at 8 tokens a sequence. Independent cotangents: P_eff rises with the batch (to its collision
    plateau). Zipf targets: it rises while collisions are few (1 to 8 sequences), then falls (16 sequences, exact;
    64 and 65536, each bracket below the one before) to the size-biased count sum p^2 / sum p^3, which the last
    bracket holds within 4%: neither proportional to the batch nor fixed in it."""
    p = _zipf(16)
    exact = [ep.collisions(b, 8, list(p), targets=list(p)) for b in (1, 2, 4, 8, 16)]
    assert all(_method(r).startswith("exact") for r in exact)
    values = [r.value for r in exact]
    assert values[0] < values[1] < values[2] < values[3] > values[4]
    plain = [ep.collisions(b, 8, list(p)).value for b in (1, 2, 4, 8, 16)]
    assert all(a < b for a, b in zip(plain, plain[1:])) and all(a < b for a, b in zip(values, plain))
    far = [ep.collisions(b, 8, list(p), targets=list(p)) for b in (64, 65536)]
    assert all(r.approximate for r in far)
    assert 1 / far[0].bracket[0] < values[4] and 1 / far[1].bracket[0] < 1 / far[0].bracket[1]
    limit = (p ** 2).sum() / (p ** 3).sum()
    assert 1 / far[1].bracket[1] < limit < 1 / far[1].bracket[0] < values[4]
    assert far[1].bracket[1] / far[1].bracket[0] < 1.04


def test_shared_mean_demo_shape():
    """262,144 uses over 50,304 uniform ids: uniform targets are `collisions`; a shared mean lowers P_eff, its
    bracket's ends within 1e-3 of each other, the lower end below the trace ratio the upper end holds at rho = 0."""
    plain = ep.collisions(256, 1024, vocab=50304)
    uniform = ep.collisions(256, 1024, vocab=50304, targets=[1 / 50304] * 50304)
    assert (uniform.inverse, uniform.bracket, uniform.approximate) == (plain.inverse, plain.bracket, True)
    r = ep.collisions(256, 1024, vocab=50304, shared=0.01)
    lower, upper = r.bracket
    assert r.approximate and r.inverse == (lower + upper) / 2 and r.error == (upper - lower) / 2
    assert plain.bracket[1] < lower and (upper - lower) / upper < 1e-3 and r.bounded


def test_from_data_reads_the_declared_laws():
    """`from_data`: a `DataLaw`'s tokens and targets select the law (uniform targets: `collisions`), the data law
    stated beside the read, the targets filled in from the tokens' counts said so."""
    from tensor_engine.assumptions import DataLaw
    p, q = tuple(float(x) for x in _zipf(16)), tuple(float(x) for x in _zipf(8))
    r = ep.from_data(DataLaw(tokens=p, targets=q), 4, 8)
    direct = ep.collisions(4, 8, p, targets=q)
    assert (r.inverse, r.bracket, r.scope) == (direct.inverse, direct.bracket, direct.scope)
    assert r.stated[0] == ep.COLLISION_READ and r.stated[1].name == "data law" and r.stated[2:] == direct.stated[1:]
    uniform = ep.from_data(DataLaw(), 4, 8, vocab=16)
    assert uniform.inverse == ep.collisions(4, 8, vocab=16).inverse and ep.TARGET_MEAN not in uniform.stated
    filled = ep.from_data(DataLaw.from_counts(range(1, 17)), 4, 8)
    assert "targets the tokens' law (filled in)" in filled.stated[1].statement
    tokens = [k / 136 for k in range(1, 17)]
    assert filled.inverse == pytest.approx(ep.collisions(4, 8, tokens, targets=tokens).inverse, rel=1e-12)
    assert filled.value < ep.from_data(DataLaw(tokens=DataLaw.from_counts(range(1, 17)).tokens), 4, 8).value


def test_chi_against_mpmath_on_both_sides_of_its_switch():
    """E[Z^2/(Z^2 + beta)^2]: the erfcx closed form below 200, the cut alternating series from 200 on."""
    mp.mp.dps = 30
    betas = [1e-2, 0.3, 5.0, 150.0, 199.999, 200.0, 200.001, 250.0, 1e4, 1e9]
    got = ep._chi(np.array(betas))
    for beta, value in zip(betas, got):
        exact = mp.quad(lambda z: z * z / (z * z + beta) ** 2 * mp.npdf(z), [-mp.inf, -1, -0.1, 0, 0.1, 1, mp.inf])
        assert value == pytest.approx(float(exact), rel=1e-10, abs=0), beta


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


def test_declared():
    r = ep.declared(170.5, "Llama probe token law (P161)")
    assert r.value == pytest.approx(170.5) and "Llama probe" in r.stated[0].statement
    assert ep.declared(math.inf, "no overlap").inverse == 0 and ep.declared(math.inf, "no overlap").value == math.inf
    assert ep.declared(1, "rank one").inverse == 1


def test_numpy_scalars_are_numbers():
    assert ep.declared(np.float32(4.0), "law").value == ep.declared(np.int64(4), "law").value == 4
    assert ep.collisions(np.int64(2), np.int32(4), vocab=np.int64(8)).inverse == ep.collisions(2, 4, vocab=8).inverse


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
    (lambda: ep.collisions(2, 4, vocab=8, targets=[0.5, 0.5], shared=0.1), "give at most one of targets"),
    (lambda: ep.collisions(2, 4, vocab=8, shared=1.5), r"shared = 1.5: the shared mean's variance share is a number"),
    (lambda: ep.collisions(2, 4, vocab=8, shared=True), r"shared = True: the shared mean's variance share"),
    (lambda: ep.collisions(2, 4, vocab=8, targets=[1.0]), "targets over one class carry no cross-entropy gradient"),
    (lambda: ep.collisions(2, 4, vocab=8, targets=[0.7, 0.7]), "targets must be a probability vector"),
    (lambda: ep.from_kernels(np.eye(3), np.ones((4, 2))), r"cotangents \(4, 2\) must be finite and T x m, T = 3"),
    (lambda: ep.from_kernels(np.eye(3), np.zeros((3, 2))), "no row moves"),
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
