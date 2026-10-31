"""Area NoRank (tensor_engine/claims/no_rank.py): the NETSOR⊤+ master theorem without rank stability.

No engine rule computes from these claims (no exponent reading). Programs use the format of tests/tp_helpers.py
(mat, tr, sig, inputs, moments) and run in float64 numpy on iid N(0, 1) matrices with g^k = W x^k / sqrt(n)
(`Ops.linear` / `Ops.linearT`, factor 1/sqrt(n)); `_limit_m` is the Monte Carlo of the limit row map.
  * `netsor_moment_rank_unstable_witness`: the witness program (one matrix, x^0 = x^1 = x^3 = 1,
    x^2 = 1 + m_1 g^0, m_1 = mean g^0). The empirical pivot of use 2 is the exact Gram-Schmidt residual
    |m_1| std(g^0) > 0 (so `RankStableG` fails at every n) and vanishes like n^-1/2 (n m_1^2 ~ chi^2_1), the limit
    pivot is 0; the fourth-moment averages approach the limit (every limit row is one standard Gaussian xi);
  * `netsor_moment_master_rank_opp` / `netsor_moment_master_moments`: a program with transposes in `RankStableOpp`
    but not `RankStableG` (a rank-unstable forward use never followed by a transposed use), whose last input is a
    product of two G-vars; its degree-3 averages approach the limit row map's;
  * `netsor_moment_factor_rewrite` (1): the rewritten program P' reproduces the moments, every column s != u, and
    column u of P as c(m) times column u of P' (executed exactly, same matrices).
"""
import math

import numpy as np
import pytest

from tensor_engine.claims import (NETSOR_MOMENT_FACTOR_REWRITE, NETSOR_MOMENT_MASTER_MOMENTS,
                                  NETSOR_MOMENT_MASTER_RANK_OPP, NETSOR_MOMENT_RANK_UNSTABLE_WITNESS,
                                  NETSOR_MOMENT_STABLE_ALL_DEGREES)

from .tp_helpers import _chol_rec_c, _cls_g, _limit_m, _moment

CLAIMS = (NETSOR_MOMENT_MASTER_MOMENTS, NETSOR_MOMENT_MASTER_RANK_OPP, NETSOR_MOMENT_RANK_UNSTABLE_WITNESS,
          NETSOR_MOMENT_STABLE_ALL_DEGREES, NETSOR_MOMENT_FACTOR_REWRITE)
LIMIT_SAMPLES = 1_000_000


def test_claims_have_no_exponent_reading():
    for claim in CLAIMS:
        assert claim.terms == () and claim.lean_scaling is None


def _execute(prog, mats, n):
    """The executed program (`Programs.GenX.gvarsT`): G-vars, moments m_0..m_K, scaled inputs x^k = sigma_k phi_k."""
    mat, tr, sig, inputs, _ = prog
    g, m, xs = [], [], []
    for k in range(len(mat)):
        m.append(_moment(prog, g, m, k, np))
        xs.append(sig[k] * inputs(g, m, k, n, np))
        w = mats[mat[k]]
        g.append((w.T if tr[k] else w) @ xs[k] / math.sqrt(n))
    m.append(_moment(prog, g, m, len(mat), np))
    return g, m, xs


def _matrices(count, n, *seed):
    rng = np.random.default_rng(seed)
    return [rng.standard_normal((n, n)) for _ in range(count)]


def _pivots(prog, xs):
    """Gram-Schmidt pivots (`cholRec` diagonal, 0⁻¹ = 0) of the inputs in the inner product (1/n) <x, x'>."""
    mat, tr = prog[0], prog[1]
    cl = [_cls_g(mat, tr, s) for s in range(len(mat))]
    gram = [[float(np.mean(a * b)) for b in xs] for a in xs]
    memo = {}
    return [_chol_rec_c(gram, cl, k, k, memo) for k in range(len(mat))]


def _assert_converges(stats, limit, var):
    """stats: {n: (seeds, q) array of averages}. Each width's seed mean is within 5 CLT standard deviations
    sqrt(var / (n seeds)) of the limit (var: the variance of one row's test value, an O(1/n) bias is far below it),
    and the mean squared error is smaller at the widest width than at the narrowest."""
    widths = sorted(stats)
    for n in widths:
        seeds = len(stats[n])
        err = np.abs(stats[n].mean(axis=0) - limit)
        assert np.all(err <= 5 * np.sqrt(var / (n * seeds))), (n, stats[n].mean(axis=0), limit)
    mse = {n: ((stats[n] - limit) ** 2).mean(axis=0) for n in widths}
    assert np.all(mse[widths[-1]] < mse[widths[0]]), mse


# ----- the witness: a rank-unstable program without transposes ---------------------------------------------------

WITNESS = ((0,) * 4, (False,) * 4, (1.0,) * 4,
           lambda g, m, k, n, lib: 1 + m[1] * g[0] if k == 2 else lib.ones(n),
           lambda g, m, b, lib: g[0] if b == 1 else None)


def test_witness_limit_row_map_is_one_gaussian_and_the_limit_pivot_is_zero():
    """m*_1 = E Z^0 = 0, so every limit input is 1: Z^0 = Z^1 = Z^2 = Z^3 = xi_0 and the pivot of use 2 is 0."""
    _, L, z, m = _limit_m(WITNESS, samples=LIMIT_SAMPLES, seed=0)
    resolution = 5 / math.sqrt(LIMIT_SAMPLES)                # m*_1 and E xi_0 are Monte Carlo means of N(0, 1)
    assert abs(m[1]) < resolution and L[2, 2] < resolution and L[1, 1] == 0.0
    for k in (1, 2, 3):
        assert np.mean((z[k] - z[0]) ** 2) < 2 * resolution ** 2
    var_fourth = 105 - 9                                    # Var(xi^4) = E xi^8 - (E xi^4)^2
    for a, b in ((0, 0), (0, 2), (2, 2), (3, 0)):
        assert abs(np.mean((z[a] * z[b]) ** 2) - 3) < 5 * math.sqrt(var_fourth / LIMIT_SAMPLES)
    assert abs(np.mean(z[2] ** 4) - 3) < 5 * math.sqrt(var_fourth / LIMIT_SAMPLES)


def test_witness_columns_are_exact_at_every_width():
    """x^0 = x^1 = x^3 = 1 on one matrix: g^0 = g^1 = g^3 exactly; g^2 = g^0 + m_1 W g^0 / sqrt(n)."""
    for n in (30, 200):
        (w,) = _matrices(1, n, 1, n)
        g, m, _ = _execute(WITNESS, [w], n)
        assert np.array_equal(g[0], g[1]) and np.array_equal(g[0], g[3])
        assert m[1] == pytest.approx(np.mean(g[0]), rel=1e-12)
        np.testing.assert_allclose(g[2], g[0] + m[1] * (w @ g[0]) / math.sqrt(n), rtol=1e-10, atol=1e-12)


def test_witness_empirical_pivot_is_positive_and_vanishes_like_n_to_minus_half():
    """The pivot of use 2 is the Gram-Schmidt residual of x^2 against x^0 = x^1 = 1, |m_1| std(g^0) > 0 for every
    draw (`RankStableG` fails), while the limit pivot is 0. n m_1^2 ~ chi^2_1 exactly (m_1 = sum_ij W_ij / n^(3/2)),
    so sqrt(n) |m_1| ~ |N(0, 1)|: its mean sqrt(2/pi) and standard deviation sqrt(1 - 2/pi) fix the band of the mean."""
    widths, seeds = (100, 400, 1600), 40
    mean_pivot, scaled = {}, []
    for n in widths:
        pivots = []
        for s in range(seeds):
            (w,) = _matrices(1, n, 2, n, s)
            g, m, xs = _execute(WITNESS, [w], n)
            pivot = _pivots(WITNESS, xs)
            assert pivot[0] == 1.0 and pivot[1] == 0.0 and pivot[2] > 0.0 and pivot[3] == 0.0
            assert pivot[2] == pytest.approx(abs(m[1]) * np.std(g[0]), rel=1e-6)
            pivots.append(pivot[2])
        mean_pivot[n] = np.mean(pivots)
        scaled.append(mean_pivot[n] * math.sqrt(n))
    sd = math.sqrt(1 - 2 / math.pi) / math.sqrt(seeds * len(widths))
    assert abs(np.mean(scaled) - math.sqrt(2 / math.pi)) < 5 * sd, scaled
    assert mean_pivot[100] > mean_pivot[400] > mean_pivot[1600]


def test_witness_fourth_moments_approach_the_limit():
    """Degree-3 averages (1/n) sum g^2_i^4 and (1/n) sum (g^0_i g^2_i)^2, and (1/n) sum g^0_i^4, converge to
    E xi^4 = 3, the value under the limit row map Z^0 = Z^2 = xi. One row's test value has variance
    Var(xi^4) = 105 - 9 = 96 (rows g^0_i, g^2_i are independent across i up to O(n^-1/2) couplings)."""
    stats = {}
    for n, seeds in ((250, 16), (1000, 8), (4000, 4)):
        rows = []
        for s in range(seeds):
            (w,) = _matrices(1, n, 3, n, s)
            g, _, _ = _execute(WITNESS, [w], n)
            rows.append([np.mean(g[2] ** 4), np.mean((g[0] * g[2]) ** 2), np.mean(g[0] ** 4)])
        stats[n] = np.array(rows)
    _assert_converges(stats, 3.0, 96.0)


# ----- transposes: RankStableOpp but not RankStableG, inputs reading products of G-vars ---------------------------

#   use 0: W^T 1 (transposed);  use 1: W 1;  m_1 = mean g^0;  use 2: W (1 + m_1 g^1) (rank-unstable);  use 3: W 1
#   (reads use 2's span again: `RankStableG` fails);  use 4: V (g^0 g^2) on a second matrix (a product of two G-vars).
#   Limit: Z^0 = xi_0, Z^1 = Z^2 = Z^3 = xi_1 (c = E xi_0 x = 0: W and W^T are independent in the limit),
#   Z^4 = xi_4 with variance E (xi_0 xi_1)^2 = 1.
TRANSPOSED = ((0, 0, 0, 0, 1), (True, False, False, False, False), (1.0,) * 5,
              lambda g, m, k, n, lib: 1 + m[1] * g[1] if k == 2 else (g[0] * g[2] if k == 4 else lib.ones(n)),
              lambda g, m, b, lib: g[0] if b == 1 else None)


def test_transposed_program_limit_row_map_and_pivots():
    """Derived limit (Z^1 = Z^2 = Z^3 = xi_1 independent of Z^0 = xi_0, Z^4 ~ N(0, 1)) against the Monte Carlo of
    the limit row map, and the pivot classes: the zero-limit-pivot uses are 2 and 3."""
    _, L, z, m = _limit_m(TRANSPOSED, samples=LIMIT_SAMPLES, seed=0)
    resolution = 5 / math.sqrt(LIMIT_SAMPLES)
    assert abs(m[1]) < resolution
    assert [L[k, k] < resolution for k in range(5)] == [False, False, True, True, False]
    for k in (2, 3):
        assert np.mean((z[k] - z[1]) ** 2) < 2 * resolution ** 2
    N = LIMIT_SAMPLES
    for value, target, var in ((np.mean(z[0] ** 4), 3, 96), (np.mean(z[2] ** 4), 3, 96),
                               (np.mean(z[0] ** 2 * z[2] ** 2), 1, 8), (np.mean(z[4] ** 4), 3, 384)):
        assert abs(value - target) < 5 * math.sqrt(var / N)


def test_transposed_program_is_rank_stable_opp_but_not_rank_stable_g():
    """The empirical pivot of use 2 (zero in the limit) is nonzero and a later use of the same matrix follows
    (`RankStableG` fails); no zero-limit-pivot use is followed by a use of the opposite orientation, so
    `RankStableOpp` holds vacuously."""
    n = 1000
    mat, tr = TRANSPOSED[0], TRANSPOSED[1]
    zero_limit = (2, 3)
    mats = _matrices(2, n, 4, n)
    pivot = _pivots(TRANSPOSED, _execute(TRANSPOSED, mats, n)[2])
    nonzero = [u for u in zero_limit if pivot[u] > 1e-12]
    assert nonzero == [2] and pivot[3] == 0.0

    def followed(u, opposite):
        return [j for j in range(u + 1, 5) if mat[j] == mat[u] and (tr[j] != tr[u] or not opposite)]
    assert [u for u in nonzero if followed(u, opposite=False)] == [2]
    assert [u for u in nonzero if followed(u, opposite=True)] == []


def test_transposed_program_fourth_moments_approach_the_limit():
    """Degree-3 averages: (1/n) sum g^0_i^4, g^2_i^4 -> 3 (variance 96); (1/n) sum g^0_i^2 g^2_i^2 -> E xi_0^2 xi_1^2
    = 1 (variance 8, so the transposed and forward columns decouple); ms of the product input (1/n) sum (g^0 g^2)^2
    -> 1 (variance 8); (1/n) sum g^4_i^4 -> 3, with variance 96 + (6 sqrt 8)^2 = 384: given the input, g^4_i are iid
    N(0, s^2) with s^2 the input's ms, 3 s^4 has the fluctuation 6 delta of s^2 = 1 + delta, Var delta = 8 / n."""
    stats = {}
    for n, seeds in ((250, 16), (1000, 8), (2000, 4)):
        rows = []
        for s in range(seeds):
            g, _, xs = _execute(TRANSPOSED, _matrices(2, n, 5, n, s), n)
            rows.append([np.mean(g[0] ** 4), np.mean(g[2] ** 4), np.mean(g[0] ** 2 * g[2] ** 2),
                         np.mean(xs[4] ** 2), np.mean(g[4] ** 4)])
        stats[n] = np.array(rows)
    _assert_converges(stats, np.array([3.0, 3.0, 1.0, 1.0, 3.0]), np.array([96.0, 96.0, 8.0, 8.0, 384.0]))


# ----- the rewrite identity ---------------------------------------------------------------------------------------

#   use 0: W 1;  use 1: U tanh(g^0);  use 2: R tanh(g^1);  m_2 = 2 + mean g^1;
#   use 3: R^T (1.3 m_2 (1 - tanh^2 g^1))  (a transposed use whose input is c(m) omega, c = 1.3 m_2);
#   use 4: U^T (g^3 (1 - tanh^2 g^0));  use 5: W tanh(g^0 + 0.5 g^4 + 0.1 g^3);
#   m_5 = mean g^3 g^4,  m_6 = mean g^3 (g^5 + g^4).
REWRITE_U = 3


def _act_prime(x):
    return 1 - np.tanh(x) ** 2


def _sgd_inputs(g, m, k, n, lib):
    return {0: lambda: lib.ones(n), 1: lambda: np.tanh(g[0]), 2: lambda: np.tanh(g[1]),
            3: lambda: m[2] * _act_prime(g[1]), 4: lambda: g[3] * _act_prime(g[0]),
            5: lambda: np.tanh(g[0] + 0.5 * g[4] + 0.1 * g[3])}[k]()


def _sgd_moments(g, m, b, lib):
    return {2: lambda: 2 + g[1], 5: lambda: g[3] * g[4], 6: lambda: g[3] * (g[5] + g[4])}.get(b, lambda: None)()


_SGD_LIKE = ((0, 1, 2, 2, 1, 0), (False, False, False, True, True, False), (1.0, 1.0, 1.0, 1.3, 1.0, 1.0),
             _sgd_inputs, _sgd_moments)


def _c(m):
    """c(m_(<u)) of the factored use: sigma_u times the moment m_2 (the loss-derivative analogue)."""
    return 1.3 * m[2]


def _omega(g, m, n, lib):
    return _act_prime(g[1])


def _rewritten(prog, u, c, omega, scale_reads=True):
    """P' of `netsor_moment_factor_rewrite`: sigma'_u = 1, phi'_u = omega, and (scale_reads) every later phi', psi' read
    the row with coordinate u multiplied by c(m_(<u)) (`rewritePhi`, `rewritePsi`, `scaleAt`)."""
    mat, tr, sig, inputs, moments = prog

    def scaled(g, m):
        if not scale_reads or len(g) <= u:
            return g
        return [c(m[:u]) * v if j == u else v for j, v in enumerate(g)]
    return (mat, tr, tuple(1.0 if k == u else s for k, s in enumerate(sig)),
            lambda g, m, k, n, lib: omega(g, m, n, lib) if k == u else inputs(scaled(g, m), m, k, n, lib),
            lambda g, m, b, lib: moments(scaled(g, m), m, b, lib))


def _rel(a, b):
    return np.linalg.norm(a - b) / np.linalg.norm(b)


@pytest.mark.parametrize("n", [40, 250])
def test_factor_rewrite_is_exact(n):
    """P and P' on the same matrices: moments, columns s != u and column u = c(m) times P' column u agree to float
    rounding; without the scaled reads the later columns differ (the identity needs `scaleAt`)."""
    prog, u = _SGD_LIKE, REWRITE_U
    rewritten = _rewritten(prog, u, _c, _omega)
    unscaled = _rewritten(prog, u, _c, _omega, scale_reads=False)
    for seed in range(3):
        mats = _matrices(3, n, 6, n, seed)
        g, m, _ = _execute(prog, mats, n)
        g2, m2, _ = _execute(rewritten, mats, n)
        g3, _, _ = _execute(unscaled, mats, n)
        coef = _c(m)
        assert abs(coef - 1) > 1                                   # the factor is far from 1: u's column really changes
        for b in range(len(m)):
            assert m2[b] == pytest.approx(m[b], rel=1e-10, abs=1e-14)
        for s in range(len(g)):
            if s == u:
                assert _rel(g[s], coef * g2[s]) < 1e-10
                assert _rel(g[s], g2[s]) > 0.5
            else:
                assert _rel(g[s], g2[s]) < 1e-10
        assert _rel(g[4], g3[4]) > 0.1 and _rel(g[5], g3[5]) > 1e-3
