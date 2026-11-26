"""Area Dropout: the claims in tensor_engine/claims/dropout.py (inverted dropout y = m x / q, the noise channel).

(a) the claims' exponent readings;
(b) the identities, exactly (rational arithmetic over a finite probability space: product-Bernoulli masks times a
    finite, correlated data law) and by Monte Carlo (fixed seeds, tolerances of a few standard errors);
(c) the Lean templates fill without a missing placeholder.

Everything imports from `tensor_engine.claims.dropout` (the area is registered in `tensor_engine.claims`).
"""
import itertools
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import Mono
from tensor_engine.claims.dropout import (AREA, CLAIMS, DROPOUT_FORWARD, DROPOUT_FRESH_PAIR, DROPOUT_NOISE,
                                          DROPOUT_NOISE_SUM)
from tests import bands

F = Fraction
DT = torch.float64


def r2(q):
    return (1 - q) / q


# ---------------------------------------------------------------- (a) exponent readings

def test_area_and_claim_names():
    assert AREA == "Dropout"
    assert [c.name for c in CLAIMS] == ["dropout_forward", "dropout_noise", "dropout_noise_sum",
                                        "dropout_fresh_pair"]
    assert len({c.name for c in CLAIMS}) == len(CLAIMS)


def test_forward_reading_is_max_of_x_and_x_plus_ratio():
    assert DROPOUT_FORWARD.terms == (((("x", F(1)),)), (("x", F(1)), ("ratio", F(1))))
    x, ratio = Mono.of(width=F(1, 2)), Mono.of(width=-1, depth=F(1, 4))
    assert DROPOUT_FORWARD.exponent(x=x, ratio=ratio) == [x, x + ratio]
    assert DROPOUT_FORWARD.exponent(x=Mono(), ratio=Mono()) == [Mono(), Mono()]       # fixed p: constants only


def test_noise_reading_is_x_plus_ratio():
    x, ratio = Mono.of(width=1), Mono.of(width=F(-1, 2), seq=F(1, 3))
    assert DROPOUT_NOISE.exponent(x=x, ratio=ratio) == [x + ratio]


def test_noise_sum_reading_is_size_half_plus_w_x_ratio():
    size, w, x, ratio = Mono.of(width=1), Mono.of(width=F(-1, 2)), Mono.of(depth=F(1, 2)), Mono.of(seq=1)
    got = DROPOUT_NOISE_SUM.exponent(size=size, w=w, x=x, ratio=ratio)
    assert got == [size / 2 + w + x + ratio]
    assert DROPOUT_NOISE_SUM.coef(0, "size") == F(1, 2)
    # an aligned sum's signal part would read size + w + x (LLN); the noise is size/2 smaller, plus the ratio
    assert got[0] == (size + w + x) - size / 2 + ratio


def test_fresh_pair_has_no_exponent_reading():
    assert DROPOUT_FRESH_PAIR.terms == ()
    assert DROPOUT_FRESH_PAIR.lean_scaling is None
    assert DROPOUT_FRESH_PAIR.theorems() == ["dropout_fresh_pair_identity_holds"]


# ---------------------------------------------------------------- (b) exact identities on a finite space

def _mask_law(q, count):
    """Product-Bernoulli law of `count` masks: list of (mask tuple, probability)."""
    return [(ms, math.prod(q if m else 1 - q for m in ms)) for ms in itertools.product((0, 1), repeat=count)]


def _expect(q, count, data, f):
    """Exact E[f(masks, d)] over product-Bernoulli masks and equally likely data outcomes d (independent)."""
    total = F(0)
    for ms, pm in _mask_law(q, count):
        for d in data:
            total += pm * F(f(ms, d))
    return total / len(data)


Q_VALUES = (F(1, 3), F(2, 5), F(1), F(3, 4))

# correlated, non-identically distributed data (n = 3): x2 = x1, x3 = s x1 + 1
DATA3 = [(z, z, s * z + 1, 2 * s - z) for z in (-2, -1, 1, 3) for s in (-1, 1)]    # (x1, x2, x3, extra)


@pytest.mark.parametrize("q", Q_VALUES)
def test_forward_exact(q):
    xs = (-1, 2, 3, F(1, 2))
    data = [(x,) for x in xs]
    ex = _expect(q, 1, data, lambda ms, d: d[0])
    ex2 = _expect(q, 1, data, lambda ms, d: d[0] ** 2)
    assert _expect(q, 1, data, lambda ms, d: F(ms[0], 1) * d[0] / q) == ex
    assert _expect(q, 1, data, lambda ms, d: (F(ms[0], 1) * d[0] / q) ** 2) == ex2 / q == (1 + r2(q)) * ex2


@pytest.mark.parametrize("q", Q_VALUES)
def test_noise_exact(q):
    n = 3
    x = lambda d, i: F(d[i])
    nu = lambda ms, d, i: F(ms[i]) * x(d, i) / q - x(d, i)
    for i in range(n):
        assert _expect(q, n, DATA3, lambda ms, d: nu(ms, d, i) ** 2) \
            == r2(q) * _expect(q, n, DATA3, lambda ms, d: x(d, i) ** 2)
        for j in range(n):
            assert _expect(q, n, DATA3, lambda ms, d: nu(ms, d, i) * x(d, j)) == 0
            if i != j:
                assert _expect(q, n, DATA3, lambda ms, d: nu(ms, d, i) * nu(ms, d, j)) == 0
        # bounded measurable functions of the whole input vector (including indicator, bounded nonlinear)
        for f in (lambda d: 1 if d[0] + d[2] > 1 else 0, lambda d: (d[0] * d[2]) % 3, lambda d: 5):
            assert _expect(q, n, DATA3, lambda ms, d: nu(ms, d, i) * f(d)) == 0


@pytest.mark.parametrize("q", Q_VALUES)
def test_noise_sum_exact_for_aligned_and_dependent_weights(q):
    """E[(sum_i w_i nu_i)^2] = r^2 sum_i E[w_i^2 x_i^2] for weights that depend on x: aligned (w = x), a
    permutation of x, a nonlinear function of the whole input; the coherent sum sum_i w_i x_i is ~ n times larger."""
    n = 3
    x = lambda d, i: F(d[i])
    weight_laws = {
        "aligned": lambda d, i: x(d, i),
        "shifted": lambda d, i: x(d, (i + 1) % n),
        "global": lambda d, i: F(sum(d[:n])) * (i + 1) - d[3],
    }
    for name, w in weight_laws.items():
        got = _expect(q, n, DATA3, lambda ms, d: sum(w(d, i) * (F(ms[i]) * x(d, i) / q - x(d, i))
                                                     for i in range(n)) ** 2)
        want = r2(q) * sum(_expect(q, n, DATA3, lambda ms, d: (w(d, i) * x(d, i)) ** 2) for i in range(n))
        assert got == want, name


def test_noise_sum_needs_independent_masks():
    """One shared mask for all coordinates (not pairwise independent) breaks the zero cross terms: the identity is
    about independent masks, so the hypothesis is not decoration."""
    q, n = F(1, 2), 3
    x = lambda d, i: F(d[i])
    got = _expect(q, 1, DATA3, lambda ms, d: sum(x(d, i) * (F(ms[0]) * x(d, i) / q - x(d, i))
                                                 for i in range(n)) ** 2)
    want = r2(q) * sum(_expect(q, 1, DATA3, lambda ms, d: x(d, i) ** 4) for i in range(n))
    assert got != want


@pytest.mark.parametrize("q", Q_VALUES)
def test_fresh_pair_exact(q):
    n = 2
    data = [(a, b, c, d) for a, b, c, d in itertools.product((-1, 2), (1, 3), (-2, 1), (0, 1))]   # x1 x2 x1' x2'
    xa = lambda d: (F(d[0]), F(d[1]))
    xb = lambda d: (F(d[2]), F(d[3]))
    # masks: (m1, m2, m1', m2')
    coherent = _expect(q, 2 * n, data, lambda ms, d: sum(F(ms[i]) * xa(d)[i] / q * F(ms[n + i]) * xb(d)[i] / q
                                                          for i in range(n)))
    assert coherent == _expect(q, 2 * n, data, lambda ms, d: sum(xa(d)[i] * xb(d)[i] for i in range(n)))
    # non-inverted masks would give q^2
    raw = _expect(q, 2 * n, data, lambda ms, d: sum(F(ms[i]) * xa(d)[i] * F(ms[n + i]) * xb(d)[i] for i in range(n)))
    assert raw == q ** 2 * _expect(q, 2 * n, data, lambda ms, d: sum(xa(d)[i] * xb(d)[i] for i in range(n)))
    # same mask: self term inflated by 1 + r^2
    same = _expect(q, 2 * n, data, lambda ms, d: sum((F(ms[i]) * xa(d)[i] / q) ** 2 for i in range(n)))
    assert same == (1 + r2(q)) * _expect(q, 2 * n, data, lambda ms, d: sum(xa(d)[i] ** 2 for i in range(n)))


@pytest.mark.parametrize("q", (F(1, 3), F(2, 5), F(1), F(3, 4)))
def test_fresh_pair_variance_exact(q):
    """Deterministic a, b, independent masks: Var(sum_i y_i y'_i) = sum_i a_i^2 b_i^2 (1/q^2 - 1)."""
    n = 3
    a, b = (F(1), F(-2), F(3, 2)), (F(2), F(1, 3), F(-1))
    cross = lambda ms, d: sum(F(ms[i]) * a[i] / q * F(ms[n + i]) * b[i] / q for i in range(n))
    data = [()]
    mean = _expect(q, 2 * n, data, cross)
    var = _expect(q, 2 * n, data, lambda ms, d: cross(ms, d) ** 2) - mean ** 2
    assert mean == sum(a[i] * b[i] for i in range(n))
    assert var == sum(a[i] ** 2 * b[i] ** 2 * (1 / q ** 2 - 1) for i in range(n))


# ---------------------------------------------------------------- (b) Monte Carlo

def _gen(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def _mask(shape, q, g):
    return (torch.rand(shape, generator=g, dtype=DT) < q).to(DT)


def _check(samples, target, tests, label=""):
    """The sample mean equals `target` within its band, one of the `tests` such checks its test function makes."""
    samples = samples.reshape(-1)
    band = bands.mean(samples.numpy(), tests)
    err = abs(samples.mean().item() - target)
    assert err <= band, f"{label}: mean {samples.mean().item():.6g} vs {target:.6g} (band {band:.2g})"


def _correlated_inputs(shape, g, mean=1.0):
    """Coordinates share a common factor z (correlated across i) plus own noise; nonzero mean."""
    z = torch.randn(shape[:-1] + (1,), generator=g, dtype=DT)
    e = torch.randn(shape, generator=g, dtype=DT)
    return mean + 0.8 * z + 0.6 * e


@pytest.mark.parametrize("q", (0.3, 0.7, 1.0))
def test_forward_moments_monte_carlo(q):
    g = _gen(1)
    N = 1_000_000
    x = 0.7 + torch.randn(N, generator=g, dtype=DT)                  # E x = 0.7, E x^2 = 1.49
    y = _mask(N, q, g) * x / q
    _check(y, 0.7, 5, "E y")
    _check(y ** 2, (1 + r2(q)) * 1.49, 5, "E y^2")
    _check(y ** 2 - (1 + r2(q)) * x ** 2, 0.0, 5, "E y^2 - (1+r^2) x^2")
    # backward: the same map on a gradient independent of the mask
    gr = torch.randn(N, generator=g, dtype=DT) * 2.0 + 0.2
    gin = _mask(N, q, g) * gr / q
    _check(gin, 0.2, 5, "E gin")
    _check(gin ** 2, (1 + r2(q)) * (4.0 + 0.04), 5, "E gin^2")


@pytest.mark.parametrize("q", (0.3, 0.8))
def test_noise_moments_monte_carlo(q):
    g = _gen(2)
    N, n = 500_000, 6
    tests = n * (3 + n + (n - 1))                                      # the checks of the loops below
    x = _correlated_inputs((N, n), g)
    nu = (_mask((N, n), q, g) / q - 1.0) * x
    s = torch.tanh(x.sum(1) - 2.0)                                    # a bounded function of the whole input
    for i in range(n):
        _check(nu[:, i] * s, 0.0, tests, f"E nu_{i} f(x)")
        _check(nu[:, i], 0.0, tests, f"E nu_{i}")
        _check(nu[:, i] ** 2 - r2(q) * x[:, i] ** 2, 0.0, tests, f"E nu_{i}^2")
        for j in range(n):
            _check(nu[:, i] * x[:, j], 0.0, tests, f"E nu_{i} x_{j}")
            if i != j:
                _check(nu[:, i] * nu[:, j], 0.0, tests, f"E nu_{i} nu_{j}")
    # the inputs themselves are strongly correlated across coordinates (so the zero above is not trivial)
    assert (x[:, 0] * x[:, 1]).mean().item() > 1.0 + 0.5


def test_noise_sum_aligned_is_clt_not_lln():
    """w = x (perfectly aligned): E[(sum_i x_i nu_i)^2] = r^2 sum_i E[x_i^4] = r^2 n E[x^4] (E x^4 = 10 for
    x ~ N(1, 1)), growing like n, while the coherent sum (sum_i x_i x_i)^2 grows like n^2."""
    q = 0.4
    means, coherent = {}, {}
    for n, N, seed in ((16, 100_000, 3), (64, 100_000, 4), (256, 40_000, 5)):
        g = _gen(seed)
        x = 1.0 + torch.randn((N, n), generator=g, dtype=DT)
        nu = (_mask((N, n), q, g) / q - 1.0) * x
        noise_sq = (x * nu).sum(1) ** 2
        _check(noise_sq, r2(q) * n * 10.0, 6, f"n={n}")
        _check(noise_sq - r2(q) * (x ** 4).sum(1), 0.0, 6, f"n={n} exact per-sample form")
        means[n] = noise_sq.mean().item()
        coherent[n] = ((x * x).sum(1) ** 2).mean().item()
    slope = lambda d: math.log(d[256] / d[16]) / math.log(256 / 16)
    assert 0.95 < slope(means) < 1.05                                # CLT: ~ n^1
    assert 1.9 < slope(coherent) < 2.05                              # LLN: ~ n^2
    assert means[256] < 0.03 * coherent[256]


def test_noise_sum_with_dependent_nonlinear_weights():
    """Weights that are functions of the whole input (so strongly dependent on x) but not of the masks."""
    q, n, N = 0.5, 12, 300_000
    g = _gen(6)
    x = _correlated_inputs((N, n), g)
    w = torch.tanh(x.roll(1, dims=1) + 0.3 * x.sum(1, keepdim=True)) * 2.0
    nu = (_mask((N, n), q, g) / q - 1.0) * x
    s = (w * nu).sum(1)
    _check(s, 0.0, 2, "mean zero")
    _check(s ** 2 - r2(q) * ((w * x) ** 2).sum(1), 0.0, 2, "second moment")


def test_noise_sum_shared_mask_fails():
    """The incoherence needs independent masks: a single mask shared by every coordinate makes the noise coherent."""
    q, n, N = 0.5, 64, 100_000
    g = _gen(7)
    x = 1.0 + torch.randn((N, n), generator=g, dtype=DT)
    nu = (_mask((N, 1), q, g) / q - 1.0) * x
    s2 = ((x * nu).sum(1) ** 2).mean().item()
    assert s2 > 10 * r2(q) * n * 10.0


@pytest.mark.parametrize("q", (0.4, 0.9))
def test_fresh_pair_and_same_mask_monte_carlo(q):
    g = _gen(8)
    N, n = 400_000, 8
    z = _correlated_inputs((N, n), g)
    xa = z
    xb = z + 0.5 * torch.randn((N, n), generator=g, dtype=DT)
    m, mp = _mask((N, n), q, g), _mask((N, n), q, g)
    ya, yb = m * xa / q, mp * xb / q
    coh = (xa * xb).sum(1)
    assert coh.mean().item() > 5.0                                     # a genuinely coherent sum
    _check((ya * yb).sum(1) - coh, 0.0, 4, "fresh pair: factor exactly 1")
    _check((m * mp * xa * xb).sum(1) - q ** 2 * coh, 0.0, 4, "non-inverted masks: factor q^2")
    _check((ya ** 2).sum(1) - (1 + r2(q)) * (xa ** 2).sum(1), 0.0, 4, "same mask: 1 + r^2")
    # the same mask on both factors also gives 1/q on the cross product of one input with itself
    _check((ya * (m * xb / q)).sum(1) - (1 / q) * coh, 0.0, 4, "same mask cross: 1/q")


@pytest.mark.parametrize("q", (0.5, 0.8))
def test_fresh_pair_variance_monte_carlo(q):
    g = _gen(9)
    N, n = 1_000_000, 6
    a = torch.tensor([1.0, -2.0, 3.0, 0.5, 1.5, -1.0], dtype=DT)
    b = torch.tensor([2.0, 1.0, -1.0, 4.0, 0.5, 1.0], dtype=DT)
    s = ((_mask((N, n), q, g) * a / q) * (_mask((N, n), q, g) * b / q)).sum(1)
    want_mean = (a * b).sum().item()
    want_var = ((a * b) ** 2).sum().item() * (1 / q ** 2 - 1)
    _check(s, want_mean, 2, "mean")
    got = s.var().item()
    band = bands.mean(((s - s.mean()) ** 2).numpy(), tests=2)        # the sample variance is that mean of squares
    assert abs(got - want_var) <= band, (got, want_var, band)


# ---------------------------------------------------------------- (c) Lean templates

@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_templates_fill(claim):
    templates = [claim.lean_identity] + ([claim.lean_scaling] if claim.lean_scaling is not None else [])
    for template in templates:
        filled = claim._fill(template)                              # raises KeyError on a missing placeholder
        assert "{c" not in filled and "{k_" not in filled
    assert "Ops." not in claim.lean_identity                        # no Lean dropout op: self-contained Mathlib
    assert claim.lean_identity.count("(") == claim.lean_identity.count(")")
    # every exponent coefficient of the terms is used by the scaling template, and only existing ones are
    if claim.lean_scaling is not None:
        for i, term in enumerate(claim.terms):
            for name, _ in term:
                assert f"{{c{i}_{name}}}" in claim.lean_scaling


@pytest.mark.parametrize("claim", CLAIMS, ids=lambda c: c.name)
def test_lean_renders(claim):
    text = claim.lean()                                             # renders with its generated readers
    assert f"def {claim.name}_identity : Prop" in text
    assert (f"def {claim.name}_scaling : Prop" in text) == (claim.lean_scaling is not None)
    assert len(claim.theorems()) == (2 if claim.lean_scaling is not None else 1)


def test_scaling_templates_are_exact_power_identities():
    """Evaluate each lean_scaling identity numerically at random real exponents (the Lean statement's content)."""
    import random
    rng = random.Random(0)
    for _ in range(20):
        N = rng.uniform(1.5, 9.0)
        xi, rho, k, a = (rng.uniform(-1.5, 1.5) for _ in range(4))
        # forward
        assert math.isclose(N ** (2 * xi) * (1 + N ** (2 * rho)),
                            N ** (2 * xi) + N ** (2 * (xi + rho)), rel_tol=1e-12)
        # noise
        assert math.isclose(N ** (2 * rho) * N ** (2 * xi), N ** (2 * (xi + rho)), rel_tol=1e-12)
        # noise sum: r^2 * n * (w x)^2 = (N^(k/2 + w + x + ratio))^2
        assert math.isclose(N ** (2 * rho) * (N ** k * (N ** (2 * a) * N ** (2 * xi))),
                            N ** (2 * (k / 2 + a + xi + rho)), rel_tol=1e-12)
