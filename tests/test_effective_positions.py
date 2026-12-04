"""effective_positions: P300 (8)'s P_eff from a declared law, checked against closed forms, an independent quadrature
over exhaustively enumerated id assignments, its own certified bracket and a seeded Gaussian draw."""
import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from scipy.integrate import quad

from tensor_engine import effective_positions as ep
from tensor_engine.errors import DerivationError
from tensor_engine.assumptions import INDEPENDENT_TOKENS
from tensor_engine.exponents import ONE
from tensor_engine.param_geometry import Share
from tests import bands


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
        assert _method(r).startswith("exact") and r.certified and r.span == (r.inverse, r.inverse)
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
    assert _method(r).startswith("approximation: the bracket's midpoint") and not r.certified and r.span == r.bracket
    assert r.inverse == (lower + upper) / 2 and r.error == (upper - lower) / 2
    assert (upper - lower) / upper < 1e-4
    assert 1 / upper == pytest.approx(1 / (1 / 262144 + (1 - 1 / 262144) / 50304), rel=1e-14, abs=0)
    assert INDEPENDENT_TOKENS in r.stated and ep.SIGN_LAW in r.stated


def _zipf(n):
    w = 1 / np.arange(1, n + 1)
    return w / w.sum()


def _shared(q):
    q = np.asarray(q)
    return float(((q - 1 / q.size) ** 2).sum()), 1 - float(q @ q)


def _given_counts(c, beta, white):
    """E[sum (c - 1) D^2 / Q | c] for D ~ N(0, white diag(c) + beta c c'), the shared mean integrated in closed form
    (rank-one determinant and Sherman-Morrison), its Laplace integral by a fine log-t trapezoid."""
    vals, mult = np.unique(c[c > 0], return_counts=True)
    vals = vals.astype(float)
    t = np.exp(np.arange(-40, 25, 0.05))[:, None] / (white * c.sum() + beta * mult @ vals ** 2)
    d = 1 + 2 * t * white * vals
    r = 1 + 2 * t * beta * (mult * vals ** 2 / d).sum(1, keepdims=True)
    num = (mult * (vals - 1) * (white * vals / d + beta * vals ** 2 / (d ** 2 * r))).sum(1)
    return 0.05 * float((np.exp(-0.5 * (mult * np.log(d)).sum(1) - 0.5 * np.log(r[:, 0])) * num * t[:, 0]).sum())


def _declared_law_mc(total, p, beta, white, draws, seed):
    """1/P_eff of each of ``draws`` multinomial count draws, (M, Z) integrated given the counts."""
    rng = np.random.default_rng(seed)
    return np.array([(1 + _given_counts(rng.multinomial(total, p), beta, white)) / total for _ in range(draws)])


def test_uniform_targets_are_collisions():
    """Uniform targets have no shared mean: the same law, method, value and bracket as no targets."""
    for args, kwargs in (((1, 3), {"vocab": 7}), ((1, 5), {"tokens": [0.5, 0.3, 0.2]}),
                         ((256, 1024), {"vocab": 50304})):
        plain = ep.collisions(*args, **kwargs)
        uniform = ep.collisions(*args, **kwargs, targets=[1 / 8] * 8)
        assert (uniform.inverse, uniform.error, uniform.bracket, uniform.certified, uniform.stated) == \
               (plain.inverse, plain.error, plain.bracket, plain.certified, plain.stated)


@pytest.mark.parametrize("total", [1024, 65536])
def test_poissonized_without_a_mean_in_the_certified_bracket(total):
    """The above-budget evaluation at beta = 0 against collisions' certified bracket (Zipf over 50,304 ids)."""
    p = _zipf(50304)
    probs, counts = np.unique(p, return_counts=True)
    integral, error = ep._poissonized(total, probs, counts, 0.0, 1.0)
    lower, upper = ep.collisions(1, total, list(p)).bracket
    assert lower - error / total <= (1 + integral) / total <= upper + error / total


@pytest.mark.parametrize("total,probs,targets", [(4, (0.5, 0.3, 0.2), (0.6, 0.3, 0.1)),
                                                 (5, (0.7, 0.2, 0.1), (0.5, 0.5, 0.0, 0.0))])
def test_shared_mean_exact_against_enumeration(total, probs, targets):
    """Exact path with a shared target mean: every id assignment, each conditional by `_given_counts`."""
    beta, white = _shared(targets)

    def given(c):       # `_given_counts`' integrand by scipy's adaptive quadrature (few ids: a slow power-law tail)
        c = c[c > 0].astype(float)

        def integrand(t):
            d = 1 + 2 * t * white * c
            r = 1 + 2 * t * beta * (c ** 2 / d).sum()
            moment = (c - 1) * (white * c / d + beta * c ** 2 / (d ** 2 * r))
            return float(np.prod(d ** -0.5) / math.sqrt(r) * moment.sum())
        return sum(quad(integrand, a, b, epsabs=0, epsrel=1e-13, limit=200)[0] for a, b in ((0, 1), (1, np.inf)))
    expected = (1 + sum(math.prod(probs[i] for i in ids) * given(np.bincount(ids, minlength=len(probs)))
                        for ids in itertools.product(range(len(probs)), repeat=total))) / total
    r = ep.collisions(1, total, list(probs), targets=list(targets))
    assert _method(r).startswith("exact") and r.bracket is None and r.certified
    assert abs(r.inverse - expected) <= min(r.error, 1e-6 * expected)      # the stated error over-estimates it


def test_a_point_mass_target_law_shares_the_whole_cotangent():
    """Targets on one of two classes: no white part, D_v = c_v M, so 1/P_eff = E[sum c^3 / sum c^2] / T given the
    multinomial counts: the exact path against every id assignment, the Poissonized one (T = 32 over Zipf(64)) against
    200,000 count draws (their t band plus its stated error)."""
    for total, probs in ((4, (0.5, 0.3, 0.2)), (6, (0.4, 0.3, 0.2, 0.1))):
        expected = 0.0
        for ids in itertools.product(range(len(probs)), repeat=total):
            c = np.bincount(ids, minlength=len(probs)).astype(float)
            expected += math.prod(probs[i] for i in ids) * (c ** 3).sum() / (c ** 2).sum()
        r = ep.collisions(1, total, list(probs), targets=[1.0, 0.0])
        assert _method(r).startswith("exact") and r.certified
        assert abs(r.inverse - expected / total) <= min(r.error, 1e-6 * expected / total)
    p = _zipf(64)
    r = ep.collisions(1, 32, list(p), targets=[1.0, 0.0, 0.0])
    assert _method(r).startswith("approximation: Poisson") and not r.certified
    c = np.random.default_rng(2).multinomial(32, p, size=200_000).astype(float)
    x = (c ** 3).sum(1) / (c ** 2).sum(1) / 32
    assert abs(r.inverse - x.mean()) < bands.mean(x) + r.error


def test_shared_mean_raw_draws():
    """The Poissonized estimate (T = 32 exceeds the exact budget with a mean) against raw draws of the declared law:
    multinomial counts, M ~ N(0, beta), Z ~ N(0, 1); 200,000 draws, their t band plus the stated error."""
    p, q = _zipf(64), _zipf(8)
    beta, white = _shared(q)
    r = ep.collisions(1, 32, list(p), targets=list(q))
    assert _method(r).startswith("approximation: Poisson") and r.bracket is None and not r.certified and r.span is None
    rng = np.random.default_rng(1)
    c = rng.multinomial(32, p, size=200_000).astype(float)
    d = c * rng.normal(size=(len(c), 1)) * math.sqrt(beta) + np.sqrt(white * c) * rng.normal(size=c.shape)
    x = (c * d * d).sum(1) / (d * d).sum(1) / 32
    assert abs(r.inverse - x.mean()) < bands.mean(x) + r.error


@pytest.fixture(scope="module")
def demo_shape():
    p = _zipf(50304)
    return p, ep.collisions(256, 1024, list(p), targets=list(p))


@pytest.mark.parametrize("batch,draws", [(1, 2000), (8, 1000), (256, 300)])
def test_shared_mean_against_the_declared_law(batch, draws, demo_shape):
    """Zipf(1) tokens over 50,304 ids, targets of the same law, T = batch x 1024: the estimate within the draws' t band
    (plus its stated error) of the declared law's mean over multinomial count draws."""
    p = demo_shape[0]
    r = demo_shape[1] if batch == 256 else ep.collisions(batch, 1024, list(p), targets=list(p))
    x = _declared_law_mc(batch * 1024, p, *_shared(p), draws, seed=batch)
    se = x.std(ddof=1) / math.sqrt(draws)
    assert abs(r.inverse - x.mean()) < bands.mean(x) + r.error and r.error < se     # the band is the draws'


def test_ratio_of_expectations_misses_the_shared_mean(demo_shape):
    """Negative control: (beta S3 + sigma^2 S2) / (beta S2 + sigma^2 T) / T, S_k the expected count power sums, is far
    outside the estimate's error and the declared law's standard error at the demo shape."""
    p, r = demo_shape
    beta, white = _shared(p)
    total = 256 * 1024
    pi2, pi3 = p @ p, p @ p ** 2
    s2 = total + total * (total - 1) * pi2
    s3 = total + 3 * total * (total - 1) * pi2 + total * (total - 1) * (total - 2) * pi3
    ratio = (beta * s3 + white * s2) / (beta * s2 + white * total) / total
    assert abs(ratio - r.inverse) > 100 * r.error and abs(ratio - r.inverse) > 0.1 * r.inverse


def _independent_successors(head, ids, q):
    """A successor table whose rows on the first ``head`` ids are the targets' law ``q`` (targets independent of the
    ids)."""
    table = np.zeros((ids, len(q)))
    table[:head] = q
    return table


@pytest.mark.parametrize("batch,seq,head", [(1, 64, 5), (2, 256, 5), (4, 1024, 16)])
def test_independent_successors_are_collisions(batch, seq, head):
    """Targets independent of the ids: K - 1/V is rank one, the closure is `collisions`' shared-mean law, so the two
    agree within their stated errors (a head of 5 of 16 ids with the tail pooled, and every id in the head)."""
    p, q = _zipf(16), _zipf(8)
    plain = ep.collisions(batch, seq, list(p), targets=list(q))
    closure = ep.collisions(batch, seq, list(p), targets=list(q), successors=_independent_successors(head, 16, q))
    assert _method(closure).startswith("closure (approximation)") and not closure.certified and closure.span is None
    assert closure.scope == plain.scope and closure.bounded
    assert abs(closure.inverse - plain.inverse) <= closure.error + plain.error
    assert closure.error < 0.05 * closure.inverse


# Referee pair (`HARD_crossover_demo_2.d/estimand.py` B): P_eff over three seeds of its Monte Carlo (out/estimand_B.out)
REFEREE_PAIR = {"shared": (5.314, 5.322, 5.314), "rotated": (6.282, 6.292, 6.310)}


def test_successors_separate_the_referee_pair():
    """Zipf(1.1) ids and successors over V = 64, T = 65,536: every id with the same successor law ('shared') or its own
    rotation of it ('rotated'), the per-id collision beta_v equal in both. The closure lands within the t band of the
    referee's three seeds plus its stated error on both members, and on their gap; the unigram law on the targets'
    marginal reads the rotated member 10% low (5.64), outside that band, so it does not separate the pair."""
    v = 64
    p = 1 / np.arange(1, v + 1) ** 1.1
    p /= p.sum()
    laws = {"shared": np.tile(p, (v, 1)), "rotated": np.stack([np.roll(p, u) for u in range(v)])}
    closure, unigram = {}, {}
    band = {name: bands.mean(seeds, 3) for name, seeds in REFEREE_PAIR.items()}     # 2 members and their gap
    for name, q in laws.items():
        closure[name] = ep.collisions(64, 1024, list(p), targets=list(p @ q), successors=q)
        unigram[name] = ep.collisions(64, 1024, list(p), targets=list(p @ q))
        error = closure[name].error / closure[name].inverse ** 2          # on P_eff
        assert abs(closure[name].value - np.mean(REFEREE_PAIR[name])) <= band[name] + error, name
    assert unigram["shared"].value == pytest.approx(5.33, abs=0.01)
    assert unigram["rotated"].value == pytest.approx(5.64, abs=0.01)
    assert np.mean(REFEREE_PAIR["rotated"]) - unigram["rotated"].value > 0.6
    assert np.mean(REFEREE_PAIR["rotated"]) - unigram["rotated"].value > band["rotated"] + \
        unigram["rotated"].error / unigram["rotated"].inverse ** 2      # the band can fire: it rejects the unigram
    referee_gap = np.mean(REFEREE_PAIR["rotated"]) - np.mean(REFEREE_PAIR["shared"])
    closure_gap = closure["rotated"].value - closure["shared"].value
    spread = math.hypot(*(np.std(seeds, ddof=1) / math.sqrt(len(seeds)) for seeds in REFEREE_PAIR.values()))
    allowed = bands.t(2, 3) * spread + sum(r.error / r.inverse ** 2 for r in closure.values())   # Welch df >= 2
    assert abs(closure_gap - referee_gap) <= allowed


def test_successor_closure_raw_draws(monkeypatch):
    """A declared table on 3 of 10 ids, the tail's successors the targets' marginal minus the table's share, T = 12:
    the closure's value, at 65,536 count draws (stated error under 0.5%), against raw draws of its declared law
    (multinomial counts, D ~ N(0, C(K - 1/V)C + C(1 - beta)) over all 10 ids, the tail's rows its pooled law), 200,000
    draws, their t band plus the stated error."""
    monkeypatch.setattr(ep, "DRAWS", 65_536)
    rng = np.random.default_rng(3)
    ids, classes, head = 10, 6, [0, 2, 5]
    p = rng.dirichlet(np.ones(ids))
    rows = rng.dirichlet(0.5 * np.ones(classes), size=len(head))
    pooled = rng.dirichlet(np.ones(classes))
    tail = 1 - p[head].sum()
    targets = p[head] @ rows + tail * pooled
    table = np.zeros((ids, classes))
    table[head] = rows
    r = ep.collisions(3, 4, list(p), targets=list(targets), successors=table)
    full = np.tile(pooled, (ids, 1))
    full[head] = rows
    kernel = full @ full.T
    c = rng.multinomial(12, p, size=200_000).astype(float)
    sigma = c[:, :, None] * (kernel - 1 / classes) * c[:, None, :] + np.einsum("ni,ij->nij", c * (1 - np.diag(kernel)),
                                                                                np.eye(ids))
    d = np.einsum("nij,nj->ni", np.linalg.cholesky(sigma + 1e-12 * np.eye(ids)), rng.normal(size=c.shape))
    x = (c * d * d).sum(1) / (d * d).sum(1) / 12
    assert r.error < 0.005 * r.inverse
    assert abs(r.inverse - x.mean()) < bands.mean(x) + r.error
    assert r.scope == ep.IdScope(ids, 12)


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
    lambda: ep.collisions(0, 4, vocab=8),
    lambda: ep.collisions(2, 4),
    lambda: ep.collisions(2, 4, [0.5, 0.5], vocab=2),
    lambda: ep.collisions(2, 4, [0.6, 0.6]),
    lambda: ep.collisions(2, 4, [1.5, -0.5]),
    lambda: ep.collisions(2, 4, vocab=0),
    lambda: ep.collisions(2, 4, vocab=8, targets=[1.0]),                    # one class: every cotangent zero
    lambda: ep.collisions(2, 4, vocab=8, targets=[0.6, 0.6]),
    lambda: ep.collisions(1, 4, vocab=2, successors=[[0.5, 0.5], [0.5, 0.5]]),       # no targets for the tail
    lambda: ep.collisions(1, 4, vocab=2, targets=[0.5, 0.5], successors=[[1.0, 0.0, 0.0]]),        # shape
    lambda: ep.collisions(1, 4, vocab=2, targets=[0.5, 0.5], successors=[[0.6, 0.6], [0.0, 0.0]]),  # row sum
    lambda: ep.collisions(1, 4, vocab=2, targets=[0.5, 0.5], successors=[[0.0, 0.0], [0.0, 0.0]]),  # no row
    lambda: ep.collisions(1, 4, vocab=2, targets=[0.9, 0.1], successors=[[0.0, 1.0], [0.0, 0.0]]),  # above marginal
    lambda: ep.collisions(1, 4, vocab=200, targets=[0.5, 0.5], successors=np.full((200, 2), 0.5)),  # head past budget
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


def test_only_the_collision_law_carries_a_scope_and_a_use_bound():
    """A declared or kernel P_eff applies wherever the read's input is Gaussian at a finite width (`_curved`: on a raw
    table, not past a norm); a collision P_eff is scoped to its id count and T (`IdScope`; graph-level reads:
    `tests/test_finite_width.py`) and establishes P_eff <= T, which a Gaussian or kernel law does not, and a declared
    one only as declared."""
    from tensor_engine import ADAM, derive_for
    from tests.plants.refusals_13 import _op
    from tests.test_finite_width import scoped
    raw, normed = (derive_for(scoped(case), ADAM) for case in ("raw", "norm"))
    for law in (ep.declared(50.0, "a test's declared P_eff"), ep.from_kernels(np.eye(4), np.ones((4, 2)))):
        assert law.misses(raw.graph, _op(raw, "W"), {}) is None
        assert "Gaussian only in the width limit past ln" in law.misses(normed.graph, _op(normed, "W"), {})
    assert ep.collisions(2, 4, vocab=8).scope == ep.IdScope(8, 8)
    assert ep.collisions(2, 4, [0.5, 0.5, 0.0]).scope == ep.IdScope(3, 8)
    assert ep.collisions(2, 4, vocab=8).bounded and ep.declared(5.0, "law", bounded=True).bounded
    shared = ep.collisions(2, 4, [0.5, 0.5, 0.0], targets=[0.7, 0.2, 0.1])
    assert shared.scope == ep.IdScope(3, 8) and shared.bounded and 1 / 8 <= shared.inverse <= 1
    unbounded = (ep.declared(5.0, "law"), ep.gaussian(np.eye(2)), ep.from_kernels(np.eye(2), np.eye(2)))
    assert not any(p.bounded for p in unbounded)


def test_from_kernels_counts_still_rows():
    """A cotangent row with d'Sd = 0 (on S's null space) has a zero gradient: it is left out of the mean and counted as
    still (`EffectivePositions.moving`)."""
    s = np.array([[1.0, 1.0], [1.0, 1.0]])
    moving = ep.from_kernels(s, np.array([[1.0], [0.3]]))
    both = ep.from_kernels(s, np.array([[1.0, 1.0], [0.3, -1.0]]))
    assert (moving.moving, both.moving) == (1.0, 0.5) and both.inverse == moving.inverse == pytest.approx(1.0)


def test_the_ceiling_brackets_every_cotangent_law_at_init():
    """`ceiling`: [1/T, E c_max / T] for any cotangent law independent of the table. E c_max is its union bound, equal
    to the exact expectation where at most one id can pass half the uses (T = 8 over 2 ids: 4 + E|c - 4| = 5.09375);
    the white and shared-mean collision laws lie inside, and a cotangent on the most likely id alone reads p_max, at
    most the ceiling; the bracket decides no side inside it (not certified, its span the bracket)."""
    r = ep.ceiling(1, 8, vocab=2)
    assert r.bracket == (0.125, pytest.approx(5.09375 / 8, rel=1e-12))
    assert not r.certified and r.span == r.bracket and r.scope == ep.IdScope(2, 8) and r.bounded
    p = 1 / np.arange(1, 65) ** 1.1
    p /= p.sum()
    for batch, seq in ((1, 16), (4, 64)):
        top = ep.ceiling(batch, seq, list(p))
        for law in (ep.collisions(batch, seq, list(p)), ep.collisions(batch, seq, list(p), targets=list(p))):
            low, high = law.span if law.span is not None else (law.inverse - law.error, law.inverse + law.error)
            assert top.bracket[0] <= low and high <= top.bracket[1], (batch, seq)
        assert p.max() <= top.bracket[1]
    assert ep.ceiling(4, 16, [1 / 64] * 64).bracket == ep.ceiling(4, 16, vocab=64).bracket
    with pytest.raises(ValueError, match="exactly one"):
        ep.ceiling(1, 4)


def test_the_ceilings_tail_sum_over_many_chunks_bounds_the_drawn_maximum():
    """At T = 4096 over 4 ids the union bound's sum runs over several CHUNKs and stops on its truncation bound: it is
    at least the mean of 200,000 multinomial draws' c_max (less 4 standard errors) and at least T p_max (to
    rounding)."""
    p = np.array([0.5, 0.2, 0.2, 0.1])
    top = ep.ceiling(1, 4096, list(p)).bracket[1] * 4096
    drawn = np.random.default_rng(5).multinomial(4096, p, size=200_000).max(1)
    assert top >= drawn.mean() - 4 * drawn.std() / math.sqrt(drawn.size) and top >= 4096 * p.max() * (1 - 1e-12)


@pytest.mark.parametrize("positions, top, members", [(1, 1, 4), (3, 1, 4), (16, 2, 8), (128, 2, 4), (7, 3, 3)])
def test_a_routed_p_eff_is_the_mean_inverse_use_count(positions, top, members):
    """`routed`'s 1/P_eff is E[1 / M] over M = 1 + Binomial(positions - 1, top / members) (the uses a tested use's member
    sums, `BALANCED_EXPOSURE`), summed exactly (a dense read at q = 1: 1 / positions); tokens per member, positions q, is
    P_eff times 1 - (1 - q)^positions; its premises are stated."""
    from math import comb
    from tensor_engine.effective_positions import routed
    q, n = top / members, positions - 1
    mean_inverse = sum(comb(n, x) * q ** x * (1 - q) ** (n - x) / (1 + x) for x in range(n + 1))
    found = routed(positions, top / members)
    assert found.inverse == pytest.approx(mean_inverse, rel=1e-12)
    assert positions * q == pytest.approx((1 - (1 - q) ** positions) / found.inverse, rel=1e-12)
    from tensor_engine.assumptions import BALANCED_EXPOSURE
    from tensor_engine.effective_positions import INDEPENDENT_COTANGENTS, UNCORRELATED_INPUTS
    assert {UNCORRELATED_INPUTS, INDEPENDENT_COTANGENTS} <= set(found.stated)    # its premises, stated
    assert (BALANCED_EXPOSURE in found.stated) == (q < 1)                        # independent selection, if routed


@pytest.mark.parametrize("positions, exposure", [(128, 1.0), (128, 0.5), (8, 0.25)])
def test_correlated_certifies_the_routed_upper_end_only_under_declared_isotropic_cotangents(positions, exposure):
    """`correlated`'s 1/P_eff interval is [`routed`'s, 1] (midpoint uncertified, deciding no side) where the user
    declares `ISOTROPIC_COTANGENTS`; undeclared, only [0, 1] (P_eff >= 1) holds and decides, unbounded by T, the
    routed interval `conditional`; `BALANCED_EXPOSURE` stated where routed, the structural reason first."""
    from tensor_engine.assumptions import BALANCED_EXPOSURE, Stated
    from tensor_engine.effective_positions import ISOTROPIC_COTANGENTS, correlated, routed
    low = routed(positions, exposure).inverse
    declaration = Stated("declared cotangent law", "a test's")
    found = correlated(positions, exposure, "a test's reason", declaration=declaration)
    free = correlated(positions, exposure, "a test's reason", "a test's contradiction")
    assert found.span == (low, 1.0) and not found.certified and found.bounded and found.conditional is None
    assert found.inverse == pytest.approx((low + 1) / 2, rel=1e-15) and found.error == pytest.approx((1 - low) / 2)
    assert {ISOTROPIC_COTANGENTS, declaration} <= set(found.stated)
    assert free.span == (0.0, 1.0) and not free.bounded and ISOTROPIC_COTANGENTS not in free.stated
    assert free.conditional.span == found.span and "a test's contradiction" in free.stated[0].statement
    for law in (found, free):
        assert "a test's reason" in law.stated[0].statement and (BALANCED_EXPOSURE in law.stated) == (exposure < 1)


def test_isotropic_cotangents_put_the_kernel_p_eff_in_the_correlated_interval_and_others_need_not():
    """`from_kernels` at correlated input Grams (Wishart plus a shared mean) and isotropic Gaussian cotangents lies in
    `correlated`'s declared-isotropy interval (1/P_eff >= 1/T, Cauchy-Schwarz); two uses correlated 0.9 with opposite
    cotangents fall outside it (P_eff = 20 > T = 2, meeting at fan-in 30.4): undeclared, the interval that decides
    holds it, its meeting unbounded, so no fan-in is read past it."""
    from tensor_engine.assumptions import Stated
    from tensor_engine.effective_positions import correlated, from_kernels
    from tensor_engine.finite_width import SignAction
    rng = np.random.default_rng(7)
    isotropic = Stated("declared cotangent law", "a test's")
    for t in (2, 5, 16):
        a = rng.normal(size=(t, t + 3))
        gram = a @ a.T / (t + 3) + np.ones((t, t))
        low, high = correlated(t, 1.0, "a test's reason", declaration=isotropic).span
        assert low <= from_kernels(gram, rng.normal(size=(t, 4000))).inverse <= high
    opposite = from_kernels([[1.0, 0.9], [0.9, 1.0]], [1.0, -1.0])
    declared, free = correlated(2, 1.0, "", declaration=isotropic), correlated(2, 1.0, "")
    assert opposite.value == pytest.approx(20.0) and opposite.inverse < declared.span[0]
    assert SignAction(opposite).meeting == pytest.approx(10 * math.pi - 1)
    assert SignAction(declared).ends[1].meeting < 4 < SignAction(opposite).meeting
    assert free.span[0] <= opposite.inverse and SignAction(free).ends[1].meeting == math.inf


def test_a_shared_readout_coefficient_moves_p_eff_off_the_white_closure_inside_the_cotangent_free_bracket():
    """Occupancies (2, 1) (S the ids' indicator Gram over T = 3 uses): cotangents a shared readout coefficient times
    independent label signs (a zero-initialised projection before a Gaussian binary readout) give 1/P_eff = 7/15
    (`from_kernels` over the sign patterns), the white closure (`gaussian`, identity cotangents) (3 - sqrt 2) / 3:
    the value reads the cotangent law, which structure does not fix; both lie in [1/T, c_max / T], which reads none."""
    gram = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=3))).T
    shared, white = ep.from_kernels(gram, signs).inverse, ep.gaussian(gram).inverse
    assert shared == pytest.approx(7 / 15, rel=1e-14) and white == pytest.approx((3 - math.sqrt(2)) / 3, rel=1e-9)
    assert all(1 / 3 <= x <= 2 / 3 for x in (shared, white))


def _refused(kind):
    from tensor_engine import provenance
    from tests.plants.refusals_13 import _dense, _op
    d = _dense(kind)
    return ep.refused(d.graph, _op(d, "W"), provenance.zero_set(d))


def _read(kind, concentrated=True):
    """``_dense(kind)``'s read W at a data law declaring its Gram concentration (``concentrated``) or not."""
    from tensor_engine import finite_width
    from tensor_engine.assumptions import DataLaw
    from tests.plants.refusals_13 import _dense
    return finite_width.counted(_dense(kind), DataLaw(concentrated=("W",) if concentrated else ()))["W"]


def test_a_dense_reads_routed_count_decides_only_at_its_declared_gram_concentration():
    """Structure does not establish a dense read's T: i.i.d. positions leave each position's energy free (x_pj =
    a_p z_pj, a_p uniform on {1, 2}: S = diag(a_p^2), 1/P_eff = E[1 / P_eff | a] = 11/20 at white cotangents over two
    positions, not 1/2), so undeclared, or with an empty `DataLaw()`, the read decides P_eff >= 1 and T
    is conditional; its declared Gram concentration (`DataLaw.concentrated`) gives T, stated."""
    from tensor_engine import finite_width
    from tests.plants.refusals_13 import _dense
    gains = [ep.gaussian(np.diag([a * a, b * b])).inverse for a in (1.0, 2.0) for b in (1.0, 2.0)]
    assert np.mean(gains) == pytest.approx(11 / 20, rel=1e-9)
    for undeclared in (finite_width.counted(_dense(None))["W"], _read(None, concentrated=False)):
        assert undeclared.span == (0.0, 1.0) and not undeclared.bounded
        assert undeclared.conditional.span == (1 / 128, 1.0) and ep.GRAM_CONCENTRATION not in undeclared.stated
        assert "Gram concentration not declared" in next(
            s for s in undeclared.stated if s.name == "correlated uses").statement
    declared = _read(None)
    assert declared.span is None and declared.limit and declared.value == 128 and declared.conditional is None
    assert ep.GRAM_CONCENTRATION in declared.stated and ep.UNCORRELATED_INPUTS not in declared.stated


def test_a_gram_concentration_is_declared_only_as_a_tuple_on_a_dense_read():
    """A declaration naming a read by a bare string, or on a routed member (exposure < 1) or a lookup read, whose P_eff
    it does not decide, is refused rather than dropped."""
    from tensor_engine import provenance
    from tensor_engine.assumptions import DataLaw
    from tests.plants.refusals_13 import HALF, _dense, _op, _scoped
    with pytest.raises(ValueError, match="not a tuple of read names"):
        DataLaw(concentrated="W")
    d = _dense(None)
    with pytest.raises(DerivationError, match="declared on a routed member"):
        ep.of_read(d.graph, _op(d, "W"), provenance.zero_set(d), 128, HALF, DataLaw(concentrated=("W",)))
    d = _scoped()
    with pytest.raises(DerivationError, match="declared on a lookup read"):
        ep.of_read(d.graph, _op(d, "W"), provenance.zero_set(d), 128, None, DataLaw(concentrated=("W",)))


def test_refused_catches_a_declared_concentration_through_a_per_position_gain_or_mixed_weights():
    """A per-position gain the graph introduces keeps distinct uses orthogonal (`provenance.position_mean` ZERO) but
    not their energies equal (S = diag(g^2): gains (1, 2) give P_eff 5/3, not 2): a position embedding's row, a fixed
    per-position table, a dense scalar copied across x's coordinates; so does a position-wise mix by dense weights
    (`Primitive.carried`). Each refuses a declared concentration: the read decides P_eff >= 1 only."""
    from tensor_engine import provenance
    from tensor_engine.provenance import ZERO, init_provenance, position_mean
    from tests.plants.refusals_13 import _dense, _op
    d = _dense("gain")
    assert position_mean((_op(d, "W").inputs[0],), init_provenance(d.graph, provenance.zero_set(d)))[0] == ZERO
    assert ep.gaussian(np.diag([1.0, 4.0])).value == pytest.approx(5 / 3, rel=1e-9)
    for kind, why in (("gain", "read pos, not sign-symmetric data"),
                      ("table", "tabled reads another position, a table or fresh randomness"),
                      ("expand", "copied spreads an input"), ("mix", "mixed does not carry every input's")):
        assert why in _refused(kind), kind
        read = _read(kind)
        assert read.limit and read.bracket == (0.0, 1.0)
        assert "its declared Gram concentration refused by structure" in next(
            s for s in read.stated if s.name == "correlated uses").statement, kind


def test_refused_checks_a_copy_along_each_axis_and_spares_a_bijective_regroup():
    """A gain on a heads axis (base 1) copied across width scales every feature along width (heads held), and a gain
    over width / heads copied across heads shrinks to one entry along heads: both refused. A merge of heads, a split
    of width into heads (bijective; read whole or per head, broadcast on heads) and a gain over width copied across
    heads growing with width copy nothing that stays few along an axis: a declared concentration gives T, a limit."""
    for kind in ("heads", "shrink"):
        assert "copied spreads an input" in _refused(kind) and _read(kind).limit and _read(kind).bracket == (0.0, 1.0)
    for kind in ("regroup", "split", "spread"):
        assert _refused(kind) is None and _read(kind).limit and _read(kind).value == 128
    assert _refused("split_heads") is None and _read("split_heads").limit and _read("split_heads").value == 512


def test_refused_catches_a_gain_the_graph_introduces_across_fixed_heads():
    """Two fixed heads, the second doubled by slice, scale and concat or by a fixed per-head table (constant over the
    positions, so `PositionMap.rows` 1), one Linear over width at each: the Gram of a position's two uses tends to
    diag(1, 4) (white cotangents: P_eff 5/3, not T = 2), a gain of the graph's own that no data declaration covers:
    refused (`_rescales`), the read deciding P_eff >= 1 only."""
    assert "joined assembles hh from 2 inputs side by side" in _refused("rescaled")
    assert "tabled is entrywise but no fixed scalar function" in _refused("tabled_heads")
    for kind in ("rescaled", "tabled_heads"):
        assert _read(kind).limit and _read(kind).bracket == (0.0, 1.0)
    assert ep.gaussian(np.diag([1.0, 4.0])).value == pytest.approx(5 / 3, rel=1e-9)


def test_refused_spares_a_uniform_gain_at_init_and_catches_a_drawn_one():
    """A layer norm's ones gain over growing width and a one-entry gain drawn at random scale every use's Gram G by g^2,
    leaving G / tr G and its trace-weighted law unchanged: not refused, the declared read giving the asymptotic T = 128
    (a limit, no certified span); a gain over width drawn at random is refused (`_rescales`)."""
    for kind in ("layernorm", "scalar"):
        read = _read(kind)
        assert _refused(kind) is None and read.span is None and read.limit and read.value == 128
    assert "drawn reads the parameter drawn, not shown a nonzero uniform gain at init" in _refused("drawn")
    assert _read("drawn").limit and _read("drawn").bracket == (0.0, 1.0)      # a random gain: past the sign law


def test_refused_reads_a_gains_effective_init_and_a_random_ones_independence():
    """A ones gain set to zero by the init override (a zero-trace Gram), and a one-entry random gain read twice
    upstream of the read (its square scaling a Gram its own first read shaped): not shown uniform gains, refused."""
    from tensor_engine import provenance
    from tests.plants.refusals_13 import _dense, _op
    d = _dense("layernorm")
    assert ep.refused(d.graph, _op(d, "W"), {"ln": "zero"}).startswith("ln reads the parameter ln, not shown")
    assert ep.refused(d.graph, _op(d, "W"), provenance.zero_set(d)) is None
    assert _refused("twice").startswith("again reads the parameter scaled, not shown a nonzero uniform gain")


def test_a_zero_fixed_gain_is_no_uniform_gain_floored_or_not():
    """A layer norm times the fixed constant 0 is 0 wherever finite (0 / 0 only where its unfloored divisor is 0):
    refused as a gain at eps 0 as at a floor (`Primitive.zero_where_finite`); the constant 1 passes."""
    from tests.plants.refusals_13 import _normed
    for eps in (0.0, 1e-5):
        assert "not shown a nonzero uniform gain" in ep._rescales(_normed(0.0, eps=eps), frozenset())
        assert ep._rescales(_normed(1.0, eps=eps), frozenset()) is None


def test_a_declared_gram_concentration_is_the_asymptotic_count_and_places_no_finite_width_meeting():
    """The premise is a limit: G_n = diag(1 + 2048 / n, 1) concentrates, yet with the cotangent on the second use
    P_eff = 66 at fan 32, not T = 2. The declared read's T is flagged `limit`, and `finite_width` leaves its step-one
    crossover undetermined rather than place a meeting at the base."""
    from tensor_engine import ADAM, finite_width
    from tensor_engine.assumptions import DataLaw
    from tests.plants.refusals_13 import _dense
    assert ep.gaussian(np.diag([1 + 2048 / 32, 1.0]), np.diag([0.0, 1.0])).value == pytest.approx(66, rel=1e-9)
    d = _dense(None)
    found = finite_width.counted(d, DataLaw(concentrated=("W",)))
    assert found["W"].limit and found["W"].value == 128
    (why,) = (why for op, _, _, why in finite_width._laws(d, ADAM, found, {"damping": 0.0}) if op.output.name == "W")
    assert why.startswith("crossover undetermined: the ") and "the asymptotic count along the ray" in why


def test_the_gram_premise_is_trace_weighted_as_the_law_reads_trace_weighted_means():
    """The premise's text against its counterexample (arithmetic, no engine computation): two uses, G = I but
    diag(1, n) with probability 1/n, the cotangent on the second: G / tr G tends to I / 2 in probability, yet
    1/P_eff = E[G_22] / E tr G tends to 2/3 (P_eff 3/2, not T = 2), as the rare step keeps Q-mass near 1/3 under
    dQ = tr G / E tr G dP, where G / tr G stays near diag(0, 1): the premise asks Q-probability."""
    n = 10**6
    weights, grams = np.array([1 - 1 / n, 1 / n]), np.array([[1.0, 1.0], [1.0, n]])     # diagonals of G
    assert weights @ grams[:, 1] / (weights @ grams.sum(1)) == pytest.approx(2 / 3, rel=1e-5)
    q = weights * grams.sum(1) / (weights @ grams.sum(1))
    assert q[1] == pytest.approx(1 / 3, rel=1e-5) and grams[1, 1] / grams[1].sum() == pytest.approx(1, rel=1e-5)
    statement = ep.GRAM_CONCENTRATION.statement
    assert "under dQ = tr G / E tr G dP" in statement
    assert "the asymptotic count, no bound at a finite width" in statement


def test_refused_catches_duplicated_uses_across_a_fixed_axis():
    """x copied into two fixed heads, one Linear over width at each: W's uses (positions x heads) read each entry of
    x twice, so the Gram has all-ones 2 x 2 blocks (two positions: P_eff 2, not T = 4) whatever is declared: refused
    (`lineage.repeated_along`), the read deciding P_eff >= 1 only."""
    assert "its uses along h read one entry of x at several of them" in _refused("duplicated")
    assert ep.gaussian(np.kron(np.eye(2), np.ones((2, 2)))).value == pytest.approx(2, rel=1e-9)
    assert _read("duplicated").limit and _read("duplicated").bracket == (0.0, 1.0)


def test_white_cotangents_cap_a_routed_read_only_with_its_energy_premise():
    """At a uniform target law white cotangents are rotation-invariant, which caps a dense read at its routed count;
    a routed member's cap also needs its uses' mean energy independent of their count M (two half-exposure members,
    M = 1, 2 equally often, energies 1, 4: 1/P_eff = E[s_M / M] / E[s_M] = 3/5, P_eff 5/3 above the cap 4/3).
    White cotangents leave it open: the member decides only P_eff >= 1; declared isotropy (which states it) caps it."""
    from tensor_engine import provenance
    from tensor_engine.assumptions import DataLaw
    from tests.plants.refusals_13 import _dense, _op
    d = _dense("gelu")
    uniform = DataLaw(targets=(0.1,) * 10)

    def read(exposure, cotangents):
        share = None if exposure == 1 else Share(ONE, Fraction(exposure))
        return ep.of_read(d.graph, _op(d, "W"), provenance.zero_set(d), 2, share, uniform, cotangents)
    assert (0.5 * 1 / 1 + 0.5 * 4 / 2) / (0.5 * 1 + 0.5 * 4) == pytest.approx(3 / 5)
    assert 1 / (3 / 5) > 1 / ep.routed(2, 0.5).inverse     # P_eff 5/3 above the cap 4/3
    member = read(0.5, ep.WHITE_COTANGENTS)
    assert member.limit and member.bracket == (0.0, 1.0) and member.conditional.span == (ep.routed(2, 0.5).inverse, 1.0)
    assert "mean energy across their count open" in member.stated[0].statement
    capped = read(0.5, ep.ISOTROPIC_COTANGENTS)                        # W reads past gelu: a width-limit cap
    assert capped.limit and capped.bracket == (ep.routed(2, 0.5).inverse, 1.0)
    assert read(1.0, ep.WHITE_COTANGENTS).limit and read(1.0, ep.WHITE_COTANGENTS).bracket == (0.5, 1.0)
