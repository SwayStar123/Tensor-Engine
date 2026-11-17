"""Certified softmax moments (`softmax_moments`) against independent high-precision integration, exact identities, and
negative controls that show each check fires; the row law's top-k draws against enumeration of the subsets."""
import itertools
import math
import time
import tracemalloc

import mpmath as mp
import numpy as np
import pytest
from scipy.special import erfc, gammaln, logsumexp, roots_hermitenorm

from tensor_engine import softmax_moments as sm
from tensor_engine.claims import SOFTMAX_BACKWARD_SECOND_MOMENT
from tensor_engine.constants import cross_entropy_gradient_ms
from tensor_engine.errors import DerivationError
from tensor_engine.primitives.keymask import KeyDraw, Visibility
from tensor_engine.primitives.softmax import _drawn, build_score_rows, row_law

mp.mp.dps = 30


def _contains(certified, reference):
    """The certified bound holds the reference and is as tight as `softmax_moments` promises: relative."""
    assert abs(certified.value - float(reference)) <= certified.bound, (certified, reference)
    assert 0 <= certified.bound <= sm.RTOL * abs(certified.value), certified


def _one_key(sigma, l, e, constant, sink):
    """E[q^l c^e] for one Gaussian key beside ``constant`` zero keys and a sink: a 1-D mpmath integral."""
    flat = constant + (mp.e ** sink if sink is not None else 0)
    return mp.quad(lambda z: mp.npdf(z) * mp.exp(l * sigma * z) / (mp.exp(sigma * z) + flat) ** (l + e),
                   [-mp.inf, -5, 0, 5, mp.inf])


@pytest.mark.parametrize("sigma", [0.5, 3.0, 10.0])
@pytest.mark.parametrize("constant, sink", [(1, None), (2, 0.7), (0, -1.0)])
def test_one_gaussian_key_against_mpmath(sigma, constant, sink):
    table = sm.row_moments(1, constant, sigma, 4, sink)
    for (parts, e), certified in table.items():
        if len(parts) > 1 or (e and not constant) or not (parts or e):
            continue
        _contains(certified, _one_key(sigma, parts[0] if parts else 0, e, constant, sink))


def test_the_rare_event_moment_against_a_2d_mpmath_integral():
    """E c^4 at score RMS 3 (fixed-seed Monte Carlo was 24% off here) for two Gaussian keys and one zero key."""
    mp.mp.dps = 20
    try:
        reference = mp.quad(lambda a, b: mp.npdf(a) * mp.npdf(b) / (mp.exp(3 * a) + mp.exp(3 * b) + 1) ** 4,
                            [-mp.inf, 0, mp.inf], [-mp.inf, 0, mp.inf])
    finally:
        mp.mp.dps = 30
    _contains(sm.row_moments(2, 1, 3.0, 4)[(), 4], reference)


def _hermite(keys, sigma, constant, sink, nodes):
    """Every degree <= 4 moment of a row of ``keys`` <= 3 Gaussian keys by a tensor Gauss-Hermite rule (independent of
    the Gamma identity)."""
    x, w = roots_hermitenorm(nodes)
    w = w / w.sum()
    s = sigma * np.stack(np.meshgrid(*[x] * keys, indexing="ij"))
    weight = math.prod(np.meshgrid(*[w] * keys, indexing="ij"))
    z = np.exp(s).sum(axis=0) + constant + (0.0 if sink is None else math.exp(sink))
    out = {}
    for (parts, e) in sm.row_moments(keys, constant, sigma, 4, sink):
        if len(parts) <= keys and (constant or not e):
            term = np.exp(sum(l * s[i] for i, l in enumerate(parts))) / z ** (sum(parts) + e)
            out[parts, e] = float((weight * term).sum())
    return out


@pytest.mark.parametrize("keys, nodes", [(2, 400), (3, 200)])
@pytest.mark.parametrize("sigma, constant, sink", [(1.0, 0, None), (2.5, 1, None), (1.5, 2, 0.3)])
def test_every_moment_against_gauss_hermite(keys, nodes, sigma, constant, sink):
    table = sm.row_moments(keys, constant, sigma, 4, sink)
    for key, reference in _hermite(keys, sigma, constant, sink, nodes).items():
        assert table[key].value == pytest.approx(reference, rel=1e-11, abs=1e-15), key


def _identity(table, gaussian, flat, r):
    """E[(sum_k q_k + flat c)^r], which is exactly 1 (the weights and the constant mass sum to 1), from the table: the
    multinomial expansion over distinct Gaussian keys (falling factorial counts) and the constant mass."""
    total = 0.0
    for j in range(r + 1):
        e = r - j
        for (parts, ee), certified in table.items():
            if ee != e or sum(parts) != j or len(parts) > gaussian:
                continue
            ways = math.factorial(j) / math.prod(math.factorial(p) for p in parts)
            ways /= math.prod(math.factorial(parts.count(p)) for p in set(parts))
            total += math.comb(r, j) * flat ** e * ways * math.perm(gaussian, len(parts)) * certified.value
    return total


@pytest.mark.parametrize("gaussian, constant, sigma, sink", [(8, 1, 3.0, None), (5, 3, 10.0, 0.5), (12, 0, 2.0, None),
                                                             (3, 1, 0.01, -2.0)])
def test_the_weights_sum_to_one_in_every_power(gaussian, constant, sigma, sink):
    table = sm.row_moments(gaussian, constant, sigma, 4, sink)
    flat = constant + (math.exp(sink) if sink is not None else 0.0)
    for r in range(1, 5):
        assert _identity(table, gaussian, flat, r) == pytest.approx(1.0, rel=1e-11)


def test_the_identity_fires_on_a_wrong_moment():
    table = dict(sm.row_moments(8, 1, 3.0, 4))
    table[(), 4] = sm.Certified(table[(), 4].value * 1.01, 0.0)      # E c^4 one percent off
    with pytest.raises(AssertionError):
        assert _identity(table, 8, 1.0, 4) == pytest.approx(1.0, rel=1e-11)


def test_a_vocabulary_row_keeps_its_weights_summing_to_one():
    """50 257 Gaussian logits: the i.i.d. factor's power F_0^(V - 1) is where precision is lost."""
    table = sm.row_moments(50257, 0, 1.5, 2)
    assert 50257 * table[(1,), 0].value == pytest.approx(1.0, rel=1e-11)
    assert _identity(table, 50257, 0.0, 2) == pytest.approx(1.0, rel=1e-11)


def test_a_lying_discretisation_bound_is_caught(monkeypatch):
    """Negative control: a per-factor bound that claims a coarse step is fine gives a value its bound does not hold."""
    reference = _one_key(3.0, 0, 4, 1, None)
    monkeypatch.setattr(sm, "_discretisation", lambda sigma, k: 1e-30)
    sm.row_moments.cache_clear()
    sm._inner.cache_clear()
    try:
        with pytest.raises(AssertionError):
            _contains(sm.row_moments(1, 1, 3.0, 4)[(), 4], reference)
    finally:
        sm.row_moments.cache_clear()
        sm._inner.cache_clear()


def test_a_coarse_outer_step_is_caught(monkeypatch):
    """Negative control on the outer rule: a step four times the certified one, with the bound still computed for
    `STEP`'s, misses the reference by more than that bound."""
    reference = _one_key(3.0, 0, 4, 1, None)
    monkeypatch.setattr(sm, "STEP", 0.75)
    monkeypatch.setattr(sm, "_outer_bound", lambda m: 2 * math.cos(sm.BETA) ** -m / math.expm1(2 * math.pi * sm.BETA
                                                                                                 / (3 / 16)))
    sm.row_moments.cache_clear()
    try:
        with pytest.raises(AssertionError):
            _contains(sm.row_moments(1, 1, 3.0, 4)[(), 4], reference)
    finally:
        sm.row_moments.cache_clear()


def _panels(lo, hi, width, order):
    """Composite Gauss-Legendre nodes and weights on [lo, hi]."""
    x, w = np.polynomial.legendre.leggauss(order)
    edges = np.linspace(lo, hi, max(1, math.ceil((hi - lo) / width)) + 1)
    half = np.diff(edges)[:, None] / 2
    return ((edges[:-1, None] + half) + half * x).ravel(), (half * w).ravel()


def _legendre(n, flat, sigma, l, e, order):
    """E[q^l c^e] (one Gaussian key with exponent l, none at l = 0) for n Gaussian keys beside constant mass ``flat``:
    the Gamma identity by composite Gauss-Legendre rules, inner in the score x = u + sigma z (the cliff e^{-e^x} fixed,
    1 - e^{-e^x} = 1 past x = 5 to e^{-148}, closed form there) and outer in u over the integrand's support (float64;
    independent of `softmax_moments`' trapezoids, nodes and certificate)."""
    m, s = l + e, 1 if l else 0

    def log_g(u):
        x, w = _panels(max(float(u.min()) - 14 * sigma, -745.0), 5.0, min(0.5, sigma / 4), order)
        z = (x[None, :] - u[:, None]) / sigma
        log_phi = -z * z / 2 - math.log(sigma * math.sqrt(2 * math.pi)) + np.log(w)
        h = np.exp(logsumexp(log_phi + np.log(-np.expm1(-np.exp(x))), axis=1)) + erfc((5 - u) / (sigma * 2 ** 0.5)) / 2
        log_f0 = np.where(h <= 0.5, np.log1p(-np.minimum(h, 0.5)), logsumexp(log_phi - np.exp(x), axis=1))
        log_fl = logsumexp(log_phi + l * (x - u[:, None]) - np.exp(x), axis=1) if l else 0.0
        return m * u - np.exp(u) * flat + (n - s) * log_f0 + log_fl - gammaln(m)

    def chunked(u):
        return np.concatenate([log_g(c) for c in np.array_split(u, max(1, len(u) // 64))])

    coarse = np.arange(-(l * sigma * sigma / 2 + 16 * sigma + math.log(n) + 100), 40.0, 0.5)
    values = chunked(coarse)
    support = coarse[values > values.max() - 75]
    u, w = _panels(support.min() - 1, support.max() + 1, 0.5, order)
    return math.exp(float(logsumexp(chunked(u) + np.log(w))))


def _reference(n, flat, sigma, l, e):
    """`_legendre` at 16 and 24 nodes per panel, which must agree to 1e-13 (so either is far inside RTOL)."""
    low, high = _legendre(n, flat, sigma, l, e, 16), _legendre(n, flat, sigma, l, e, 24)
    assert high == pytest.approx(low, rel=1e-13)
    return high


@pytest.mark.parametrize("n, sigma", [(10_000, 10.0), (1_000_000, 10.0)])
def test_rare_moments_at_large_n_against_gauss_legendre(n, sigma):
    """E c^4 and E q^2 c^2 at 1e-60 .. 1e-81: certified relatively (the pure constant moment by (26) on the base nodes,
    the mixed one by (24) on the widened pass)."""
    table = sm.row_moments(n, 1, sigma, 4)
    for parts, e in (((), 4), ((2,), 2)):
        _contains(table[parts, e], _reference(n, 1.0, sigma, parts[0] if parts else 0, e))
    for certified in table.values():
        assert certified.bound <= sm.RTOL * certified.value


def test_rare_moments_at_sigma_30_within_budget():
    """n = 1e4, sigma = 30: E c^4 = 1.2e-157 and E q^2 c^2 = 9.7e-89 certified relatively within 120 s and 1 GB (the
    widened pass measured 37 s, 0.25 GB peak RSS)."""
    sm.row_moments.cache_clear()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        table = sm.row_moments(10_000, 1, 30.0, 4)
        seconds, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert seconds < 120 and peak < 1e9, (seconds, peak)
    for parts, e in (((), 4), ((2,), 2)):
        _contains(table[parts, e], _reference(10_000, 1.0, 30.0, parts[0] if parts else 0, e))


@pytest.mark.parametrize("n", [10 ** 15, 10 ** 40])
def test_sum_p2_at_huge_n_against_gauss_legendre(n):
    """At sigma = sqrt(2 ln n) (the freezing point): the per-factor tolerance scales with n, the base nodes reach far
    enough that the absolute truncation (22) stays relative-small."""
    sigma = math.sqrt(2 * math.log(n))
    certified = sm.sum_p2(n, sigma)
    reference = n * _reference(float(n), 0.0, sigma, 2, 0)
    _contains(sm.Certified(certified.value / n, certified.bound / n), reference / n)


def test_an_invalid_bound_raises(monkeypatch):
    """Negative control: n = 1e40 on nodes |z| <= 14 (the old fixed reach) leaves a mass n erfc(14 / sqrt 2) = 2e-4 per
    unit outside, which the old closure turned into a negative bound that certified 0.0609 (exact 0.060941); now it
    raises, as does any relative error >= 1."""
    monkeypatch.setattr(sm, "_reach", lambda tail: 14.0)
    sm.row_moments.cache_clear()
    try:
        with pytest.raises(DerivationError):
            sm.sum_p2(10 ** 40, math.sqrt(2 * math.log(10 ** 40)))
    finally:
        sm.row_moments.cache_clear()
    assert sm._close(1.0, 0.0, 0.5, 1.0, 0.0) == math.inf and sm._close(1.0, 0.0, 1.0, 0.0, 0.0) == math.inf
    with pytest.raises(DerivationError):
        sm._certify("negative", 0.06, -1.0)


def test_a_rare_mixed_moment_past_the_budget_raises(monkeypatch):
    """Negative control: with room for the base pass (3.4e6 cells) but not the widened one (9.7e6), E q^2 c^2 at 2e-36
    is not certified absolutely: it raises."""
    monkeypatch.setattr(sm, "BUDGET", 5 * 10 ** 6)
    sm.row_moments.cache_clear()
    try:
        with pytest.raises(DerivationError, match="grid cells") as raised:
            sm.row_moments(10_000, 1, 10.0, 4)
        assert "((), 1)" not in str(raised.value)           # the widened pass's moments only: the base pass fit
    finally:
        sm.row_moments.cache_clear()


def _lattice_left(lo, k, a, m, others, sigma):
    """A key's exact tilted lattice mass below -lo given the others' mass ``others`` (lattice z = j k, |z| <= 60)."""
    z = k * np.arange(-math.ceil(60 / k), math.ceil(60 / k) + 1)
    log_f = -z * z / 2 + a * sigma * z - m * np.logaddexp(math.log(others), sigma * z)
    return math.exp(float(logsumexp(log_f[z < -lo - k / 2]) - logsumexp(log_f)))


@pytest.mark.parametrize("sigma", [0.5, 3.0, 10.0])
def test_the_left_tail_bound_holds_on_the_lattice(sigma):
    """`_tails`' (1 + 1/D)^m bound (eq. 26 extended to a selected key) against the exact lattice fraction, where the
    shifted bound (24) mostly does not apply (reach below (m - a) sigma); without the (1 + 1/D)^m factor it fails."""
    k, lo, m, flat = 1 / 64, 1.0, 4, 1.0
    needed = []
    for a in range(m):
        bound = sm._tails(lo, math.inf, a, m, flat, sigma)
        for others in (flat, flat + 5, 1e6):
            exact = _lattice_left(lo, k, a, m, others, sigma)
            assert exact <= bound, (a, others, exact, bound)
            needed.append(exact / (bound / (1 + 1 / flat) ** m))
    assert max(needed) > 1


def _overlap_mc(n, sigma, rho, draws, seed):
    """E sum_e p_e p'_e by Monte Carlo: (mean, standard error)."""
    rng = np.random.default_rng(seed)
    x = sigma * rng.standard_normal((draws, n))
    y = rho * x + sigma * math.sqrt(1 - rho * rho) * rng.standard_normal((draws, n))
    p, q = np.exp(x - x.max(1, keepdims=True)), np.exp(y - y.max(1, keepdims=True))
    f = (p * q).sum(1) / (p.sum(1) * q.sum(1))
    return f.mean(), f.std() / math.sqrt(draws)


@pytest.mark.parametrize("n, sigma, rho", [(6, 2.0, -0.5), (6, 2.0, 0.7)])
def test_overlap_of_several_logits_against_monte_carlo(n, sigma, rho):
    """n > 2, both shared and private parts, rho < 0 and > 0: within 5 standard errors of 2e6 draws; a 1% shift of the
    value is outside them."""
    certified = sm.overlap(n, sigma, rho)
    mean, error = _overlap_mc(n, sigma, rho, 2_000_000, 0)
    assert abs(certified.value - mean) < 5 * error
    assert abs(1.01 * certified.value - mean) > 5 * error


def test_a_sink_without_constant_keys():
    """Two Gaussian keys and a sink: q's moments against Gauss-Hermite; there is no constant weight."""
    table = sm.row_moments(2, 0, 1.5, 4, 0.4)
    for key, reference in _hermite(2, 1.5, 0, 0.4, 400).items():
        assert table[key].value == pytest.approx(reference, rel=1e-11, abs=1e-15), key
    assert table[(), 1].value == 0.0


def _pair(sigma, rho):
    """E sum_e p_e p'_e for two logits per row: p_1 = logistic(d) with d, d' the rows' logit differences, bivariate
    normal of variance 2 sigma^2 and correlation rho (a 2-D mpmath integral)."""
    mp.mp.dps = 20
    try:
        def f(a, b):
            d, dd = sigma * math.sqrt(2) * a, sigma * math.sqrt(2) * (rho * a + math.sqrt(1 - rho * rho) * b)
            p, q = 1 / (1 + mp.exp(-d)), 1 / (1 + mp.exp(-dd))
            return mp.npdf(a) * mp.npdf(b) * (p * q + (1 - p) * (1 - q))
        return mp.quad(f, [-mp.inf, 0, mp.inf], [-mp.inf, 0, mp.inf])
    finally:
        mp.mp.dps = 30


@pytest.mark.parametrize("sigma, rho", [(1.0, 0.5), (2.0, -0.3), (3.0, 0.9), (1.0, 1e-6)])
def test_overlap_against_mpmath(sigma, rho):
    _contains(sm.overlap(2, sigma, rho), _pair(sigma, rho))


@pytest.mark.parametrize("n", [3, 64, 2000])
def test_overlap_limits(n):
    """Independent rows overlap 1 / n exactly; identical rows give E sum p^2 (`sum_p2`)."""
    assert sm.overlap(n, 1.3, 0.0).value == pytest.approx(1 / n, rel=1e-11)
    assert sm.overlap(n, 1.3, 1.0).value == pytest.approx(sm.sum_p2(n, 1.3).value, rel=1e-11)


def test_overlap_at_sigma_30_within_budget():
    """sigma = 30 (283-318 s and 3.5 GB before the blocked contraction): within 60 s and 1 GB of numpy memory, and the
    independent limit rho = 0 still 1 / n."""
    sm.overlap.cache_clear()
    tracemalloc.start()
    start = time.perf_counter()
    try:
        certified = sm.overlap(8, 30.0, 0.5)
        seconds, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert seconds < 60 and peak < 1e9, (seconds, peak)
    assert 0 <= certified.bound <= sm.RTOL * certified.value
    _contains(sm.overlap(8, 30.0, 0.0), 1 / 8)


def test_a_small_anticorrelated_overlap_retries_its_reach(monkeypatch):
    """At n = 5, sigma = 8, rho = -0.95 the value is far below 1 / n, so the first reach does not certify and `overlap`
    redoes it for the value found: two passes, certified, and within its bound of one pass on nodes |z| <= 14."""
    calls = []
    first = sm._overlap_sum
    monkeypatch.setattr(sm, "_overlap_sum", lambda *args: calls.append(args) or first(*args))
    sm.overlap.cache_clear()
    try:
        certified = sm.overlap(5, 8.0, -0.95)
    finally:
        sm.overlap.cache_clear()
    assert len(calls) == 2
    value, bound = first(5, 8.0 * math.sqrt(0.95), 8.0 * math.sqrt(0.05), -1, 14.0)
    assert abs(certified.value - value) <= certified.bound + bound
    _contains(certified, value)


def test_a_correlation_past_one_by_rounding_is_one_and_beyond_it_raises():
    assert sm.overlap(4, 1.3, 1 + 2 ** -52) == sm.overlap(4, 1.3, 1.0)
    for rho in (1.01, float("nan")):
        with pytest.raises(DerivationError):
            sm.overlap(4, 1.3, rho)


@pytest.mark.parametrize("sigma", [0.3, 2.0])
def test_cross_entropy_gradient_against_mpmath(sigma):
    """V = 2: E|p|^2 = E[l(d)^2 + l(-d)^2], l the logistic, d ~ N(0, 2 sigma^2)."""
    square = mp.quad(lambda z: mp.npdf(z) * (1 / (1 + mp.exp(-sigma * math.sqrt(2) * z)) ** 2
                                            + 1 / (1 + mp.exp(sigma * math.sqrt(2) * z)) ** 2), [-mp.inf, 0, mp.inf])
    assert cross_entropy_gradient_ms(2, sigma) == pytest.approx(float((square - 1 + 1) / 2), rel=1e-11)
    assert cross_entropy_gradient_ms(2, 0.0) == 1 / 4                   # the uniform claim


# ----- the row law: top-k draws, the claim's formula ------------------------------------------------------------------

def test_hypergeometric_draws_sum_to_one_and_hold_the_needed_keys():
    groups = ((3, 2, 2), (4, 0, 4))                   # 3 Gaussian + 2 constant, 2 seen; a fixed group of 4
    assert sum(_drawn(groups, ((0, 0), (0, 0))).values()) == pytest.approx(1.0, rel=1e-15)
    # one specific Gaussian and one specific constant key both seen: 1 / C(5, 2) of the subsets
    assert sum(_drawn(groups, ((1, 1), (0, 0))).values()) == pytest.approx(1 / 10, rel=1e-15)


def _enumerated(draw, constant, score_rms, statistic):
    """``statistic`` of the row law averaged over every subset each row may see (rows independent, uniform subsets)."""
    per_row = []
    for t in range(len(draw.group)):
        options = []
        for g in range(draw.count.shape[1]):
            keys = np.flatnonzero(draw.group[t] == g)
            options.append(list(itertools.combinations(keys, min(draw.count[t, g], len(keys)))))
        per_row.append([sum(choice, ()) for choice in itertools.product(*options)])
    total, count = 0.0, 0
    for choice in itertools.product(*per_row):
        visible = np.zeros(draw.group.shape, dtype=bool)
        for t, keys in enumerate(choice):
            visible[t, list(keys)] = True
        total = total + statistic(row_law(visible, score_rms, 4, constant))
        count += 1
    return total / count


def test_top_k_rows_match_enumeration_over_the_subsets():
    """Two rows: a top-2 of five keys (one constant) beside a fixed key, and a top-3 of four: the law's pair and
    single-row degree-4 sums equal the average over every subset."""
    group = np.array([[0, 0, 0, 0, 0, 1], [-1, 0, 0, 0, 0, -1]])
    draw = KeyDraw(group, np.array([[2, 1], [3, 0]]))
    constant = np.arange(6) == 4
    rms = np.array([1.2, 0.8])
    v = np.random.default_rng(0).standard_normal((6, 6))
    v = v @ v.T
    stats = [lambda law: law.pairs("a", "b", [(v, "ab")], "tu"),
             lambda law: law.within("ab", "cd", [(v, "bc"), (v, "ad")], "t")]
    law = row_law(draw, rms, 4, constant)
    for statistic in stats:
        np.testing.assert_allclose(statistic(law), _enumerated(draw, constant, rms, statistic), rtol=1e-11, atol=1e-14)


def test_a_top_k_visibility_draws_rather_than_masks():
    topk = Visibility("topk", count=2, within=Visibility("blocks", block=2))
    with pytest.raises(ValueError):
        topk.mask(8)
    draw = Visibility.join((Visibility("window", count=3), topk)).draw(8)
    assert draw.count.shape == (8, 2)
    assert (draw.seen == np.minimum(np.arange(8) + 1, 3) + np.minimum(np.arange(8) // 2, 2)).all()


@pytest.mark.parametrize("sigma", [0.0, 1.0, 3.0])
def test_the_claims_formula_is_the_laws_sandwich_at_independent_values(sigma):
    """`RowLaw.mean_of` of the claim's row energy (its polynomial, monomial by monomial) equals the law's own
    Sum_t tr E[A_t A_t]: the two exact readings of one moment; a changed formula moves it."""
    visible = np.c_[Visibility("causal").mask(4, 4), np.ones(4, dtype=bool)]
    constant = np.arange(5) == 4
    formula = SOFTMAX_BACKWARD_SECOND_MOMENT.formula
    rows = build_score_rows(visible, sigma, formula, constant)
    eye = np.eye(5)
    sandwich = rows._within(eye, [(eye, "ji")], "t").sum() / 4
    assert rows.unit_energy == pytest.approx(sandwich, rel=1e-12)
    shifted = build_score_rows(visible, sigma, lambda p: 1.001 * formula(p), constant)
    assert shifted.unit_energy == pytest.approx(1.001 * sandwich, rel=1e-12)
