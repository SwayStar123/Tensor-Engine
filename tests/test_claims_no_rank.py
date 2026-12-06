"""Area NoRank (tensor_engine/claims/no_rank.py): the NETSOR⊤+ master theorem without rank stability.

No engine rule computes from these claims (no exponent reading). Programs use the format of tests/tp_helpers.py
(mat, tr, sig, inputs, moments) and run in float64 numpy on iid N(0, 1) matrices with g^k = W x^k / sqrt(n)
(`Ops.linear` / `Ops.linearT`, factor 1/sqrt(n)); `_limit_m` is the Monte Carlo of the limit row map.
  * `netsor_moment_rank_unstable_witness`: the witness program (one matrix, use 0 transposed with input 1, uses 1, 2, 3
    forward with inputs g^0, g^0 + m_1 (g^0)^2, g^0, m_1 = mean g^0). The empirical pivot of use 2 is the exact
    Gram-Schmidt residual |m_1| sqrt(mean g^4 - (mean g^3)^2 / mean g^2) > 0 (so `RankStableG` fails at every n) and
    shrinks like n^-1/2, the limit pivot is 0; the limit rows are Z^0 = xi_0, Z^1 = Z^2 = Z^3 = xi_1 + 1 (the Zdot
    term) and the degree-3 averages approach them;
  * `netsor_moment_master_rank_opp` / `netsor_moment_master_moments`: a program with transposes in `RankStableOpp`
    but not `RankStableG` (a rank-unstable forward use never followed by a transposed use), whose last input is a
    product of two G-vars; its degree-3 averages approach the limit row map's;
  * `netsor_moment_factor_rewrite` (1): the rewritten program P' reproduces the moments, every column s != u, and
    column u of P as c(m) times column u of P' (executed exactly, same matrices);
  * the spike of `netsor_moment_master_rank_opp` ("not covered"): a normalised vanishing Gram-Schmidt residual whose
    fourth moment grows like n^(1/2) while the G-vars' moments stay at their limits;
  * `netsor_moment_master_zdot`: in the same spike program the Z-dot term of the spiky direction has a bounded fourth
    moment (its coefficient is O(n^(-1/2)), derived) while the direction's grows (observed here, not proved: ZdotMom
    holds where the direction bounds fail);
  * `netsor_mlp_sgd_step_all_degrees`: the SGD-step program of tests/test_claims_programs.py with l'(f*) = 0 (squared
    loss, target 0), where use 5 has a zero limit pivot and a nonzero empirical one: degree-3 averages still converge.
"""
import math

import numpy as np
import pytest
import torch

from tensor_engine.claims.no_rank import CLAIMS

from tests import bands
from .test_claims_programs import ETA, RHO_M, _limit_deg, _prog_mlp, _run_m
from .tp_helpers import _chol_rec_c, _cls_g, _limit_m, _moment

pytestmark = pytest.mark.on_change("tensor_engine/claims/no_rank.py", "tensor_engine/torch_ops.py",
                                   "tensor_engine/torch_optim.py", "tensor_engine/calculus.py", "tensor_engine/tp/")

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


def _assert_converges(stats, limit, var=None, limit_var=0.0):
    """stats: {n: (seeds, q) array of averages}. Each width's seed mean is within 5 standard errors of the limit, and
    the mean squared error is smaller at the widest width than at the narrowest. The CLT standard error of an average
    is sqrt(var / (n seeds)) with var = n Var(average) (an O(1/n) bias is far below it); var=None estimates it by the
    seeds' sample variance; limit_var adds the Monte Carlo variance of the limit itself."""
    widths = sorted(stats)
    for n in widths:
        seeds = len(stats[n])
        se2 = stats[n].var(axis=0, ddof=1) / seeds if var is None else var / (n * seeds)
        err = np.abs(stats[n].mean(axis=0) - limit)
        assert np.all(err <= 5 * np.sqrt(se2 + limit_var)), (n, stats[n].mean(axis=0), limit)
    mse = {n: ((stats[n] - limit) ** 2).mean(axis=0) for n in widths}
    assert np.all(mse[widths[-1]] < mse[widths[0]]), mse


# ----- the witness: a rank-unstable program with a transpose and a nonzero Zdot term -------------------------------

WITNESS = ((0,) * 4, (True, False, False, False), (1.0,) * 4,
           lambda g, m, k, n, lib: lib.ones(n) if k == 0 else (g[0] + m[1] * g[0] ** 2 if k == 2 else g[0]),
           lambda g, m, b, lib: g[0] if b == 1 else None)


def test_witness_limit_row_map_is_xi0_then_xi1_plus_one():
    """m*_1 = E Z^0 = 0 and Z^0 = xi_0, so the limit inputs of uses 1, 2, 3 coincide (pivot of use 2 is 0) and
    Z^1 = Z^2 = Z^3 = xi_1 + c dir_0 with c = E xi_0 Z^0 = 1 and dir_0 = 1 (the Zdot term of W W^T 1 / n ~ 1): the
    Monte Carlo of the limit row map on the same xi. Plug-in coefficients (c, L_11 = sqrt c, both the mean of xi_0^2,
    variance 2/N) give ms(Z^1 - xi_1 - 1) = 1.25 (c - 1)^2; L_22 sqrt(3) |m_1| and ms(Z^2 - Z^1) ~ 3 m_1^2 (the
    residual of Z^0^2 against Z^0 has norm sqrt 3), m_1 = mean xi_0 with variance 1/N."""
    n_mc = LIMIT_SAMPLES
    c, L, z, m = _limit_m(WITNESS, samples=n_mc, seed=0)
    xi = np.random.default_rng(0).standard_normal((4, n_mc))
    assert abs(m[1]) < bands.gaussian_mean(n_mc, 1.0, tests=2)
    assert L[0, 0] == 1.0
    assert abs(L[1, 1] ** 2 - 1) < bands.second_moment_rel(n_mc, 3, tests=2)       # L_11^2 = mean xi_0^2
    assert L[2, 2] < 5 * math.sqrt(3 / n_mc) and L[3, 3] < 1e-6
    assert np.mean((z[0] - xi[0]) ** 2) < 1e-20
    assert np.mean((z[1] - xi[1] - 1) ** 2) < 1.25 * 25 * 2 / n_mc
    for k in (2, 3):
        assert np.mean((z[k] - z[1]) ** 2) < 4 * 25 / n_mc


def test_witness_columns_are_exact_at_every_width():
    """g^0 = W^T 1 / sqrt n, g^1 = W g^0 / sqrt n, g^3 = g^1 (same input), g^2 = g^1 + m_1 W (g^0)^2 / sqrt n with
    m_1 = mean g^0; mean g^1 = ms(g^0) (= chi^2_n / n, variance 2/n) exactly."""
    for n in (30, 200):
        (w,) = _matrices(1, n, 1, n)
        g, m, _ = _execute(WITNESS, [w], n)
        np.testing.assert_allclose(g[0], w.T @ np.ones(n) / math.sqrt(n), rtol=1e-12)
        np.testing.assert_allclose(g[1], w @ g[0] / math.sqrt(n), rtol=1e-10, atol=1e-12)
        assert np.array_equal(g[1], g[3])
        assert m[1] == pytest.approx(np.mean(g[0]), rel=1e-12)
        np.testing.assert_allclose(g[2], g[1] + m[1] * (w @ g[0] ** 2) / math.sqrt(n), rtol=1e-10, atol=1e-12)
        assert np.mean(g[1]) == pytest.approx(np.mean(g[0] ** 2), rel=1e-10)


def test_witness_empirical_pivot_is_positive_and_vanishes_like_n_to_minus_half():
    """The pivot of use 2 is the Gram-Schmidt residual of x^2 = g^0 + m_1 (g^0)^2 against x^1 = g^0 (use 0 is the other
    class): |m_1| sqrt(M_4 - M_3^2 / M_2) with M_k = mean (g^0)^k, > 0 for every draw (`RankStableG` fails) while the limit
    pivot is 0. g^0 is exactly iid N(0, 1), so M_4 -> 3, M_3 -> 0, M_2 -> 1 and sqrt(n) m_1 ~ N(0, 1) exactly
    (m_1 = sum_ij W_ij / n^(3/2)): sqrt(n) pivot -> sqrt(3) |N(0, 1)|, mean sqrt(6 / pi), sd sqrt(3 (1 - 2 / pi))."""
    widths, seeds = (200, 800, 1600), 40
    mean_pivot, scaled = {}, []
    for n in widths:
        pivots = []
        for s in range(seeds):
            (w,) = _matrices(1, n, 2, n, s)
            g, m, xs = _execute(WITNESS, [w], n)
            pivot = _pivots(WITNESS, xs)
            assert pivot[0] == 1.0 and pivot[1] > 0.5 and pivot[2] > 0.0 and pivot[3] < 1e-6
            moments = [np.mean(g[0] ** k) for k in (2, 3, 4)]
            exact = abs(m[1]) * math.sqrt(moments[2] - moments[1] ** 2 / moments[0])
            assert pivot[2] == pytest.approx(exact, rel=1e-6)
            pivots.append(pivot[2])
        mean_pivot[n] = np.mean(pivots)
        scaled.append(mean_pivot[n] * math.sqrt(n))
    band = bands.gaussian_mean(seeds, math.sqrt(3 * (1 - 2 / math.pi)), tests=len(widths))   # a width's mean sqrt(n) pivot
    for n, v in zip(widths, scaled):                                      # per width: the n^(-1/2) rate, not just a trend
        assert abs(v - math.sqrt(6 / math.pi)) < band, (n, scaled)


def test_witness_fourth_moments_approach_the_limit():
    """Degree-1 and degree-3 averages mean g^1, ms(g^1), (1/n) sum g^1_i^4, (1/n) sum g^2_i^4 converge to E Z^1,
    E Z1^2, E Z1^4, E Z2^4 = 1, 2, 10, 10 (Z^2 = Z^1 = xi + 1). Given g^0, g^1 = r^2 1 + r (xi - mean xi) exactly with
    r^2 = ms(g^0) and xi iid N(0, 1) independent of g^0 (W = 1 g^0^T / n + P W'), so the rows are not independent and
    n Var = 2, 20, 1976 is the delta method over r^2 (n Var(r^2) = 2) and the Hermite expansion of the centred moments
    (n Var = 3^2 2 + 2 for ms; 28^2 2 + 12^2 2! + 4^2 3! + 4! for the fourth moment). g^2 - g^1 = O(m_1) with
    zero-mean entries, so its average effect on the fourth moment is O(1/n) and n Var(g^2 fourth moment) is the same."""
    stats = {}
    for n, seeds in ((250, 32), (1000, 12), (4000, 5)):
        rows = []
        for s in range(seeds):
            (w,) = _matrices(1, n, 3, n, s)
            g, _, _ = _execute(WITNESS, [w], n)
            rows.append([np.mean(g[1]), np.mean(g[1] ** 2), np.mean(g[1] ** 4), np.mean(g[2] ** 4)])
        stats[n] = np.array(rows)
    _assert_converges(stats, np.array([1.0, 2.0, 10.0, 10.0]), var=np.array([2.0, 20.0, 1976.0, 1976.0]))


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
        assert abs(value - target) < bands.gaussian_mean(N, math.sqrt(var), tests=4)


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


# ----- one SGD step with l'(f*) = 0 ---------------------------------------------------------------------------------

def _zero_derivative_stats(g, m):
    """(1/n) sum g^6^4, (g^6 g^3)^2 (degree 3), the normalised residual (g^5 / m_4)^4 (l'(m_4) = m_4 factored out of use
    5) and the fourth moment of the first-layer feature change eta rho g^5 act'(g^0)."""
    g = [x.numpy() for x in g]
    dh1 = ETA * RHO_M * g[5] * (1 - np.tanh(g[0]) ** 2)
    return [np.mean(g[6] ** 4), np.mean((g[6] * g[3]) ** 2), np.mean((g[5] / m[4]) ** 4), np.mean(dh1 ** 4)]


def test_mlp_sgd_step_degree_three_averages_with_zero_loss_derivative():
    """`netsor_mlp_sgd_step_all_degrees` where it is new: squared loss, target 0, so l'(f) = f and l'(m*_4) = 0 (m_4 =
    <v, tanh h2>_n ~ N(0, ms(tanh h2) / n) given h2). Use 5, x^5 = l'(m_4) v act'(h2), then has limit pivot 0 (Z^5 = 0)
    and empirical pivot ||x^5||_n = |m_4| ||v act'(h2)||_n > 0 in every draw (the rank instability); at every
    width the seed mean of sqrt(n) times it matches E |N(0, 1)| sqrt(a b), a = E tanh(Z^3)^2, b = E (Z^2 act'(Z^3))^2
    (the n^(-1/2) rate: sqrt(n) m_4 -> sqrt(a) N(0, 1), ||v act'(h2)||_n -> sqrt(b)). Factoring l'(m_4) out (the
    program with l' = 1) gives g^5 = m_4 g^5' exactly, with nonzero limit pivot; the degree-3 averages of g^6, g^6 g^3,
    of g^5 / m_4 (limit from the program with l' = 1) and of the feature change (limit 0, since Z^5 = 0) approach the
    limit row map's."""
    prog, prog_c = _prog_mlp(dl_override=lambda f: f), _prog_mlp(dl_override=lambda f: 1.0)
    samples = 400_000
    L, z, _ = _limit_deg(prog, exact_m={4: 0.0}, samples=samples, with_m=True)
    Lc, zc = _limit_deg(prog_c, samples=samples)
    assert L[3, 3] > 0.3 and L[5, 5] == 0.0 and np.all(z[5] == 0.0)           # zero limit pivot, Z^5 = 0
    assert Lc[5, 5] > 0.3                                                      # the factored input has a nonzero pivot
    gen, gen_c = torch.Generator().manual_seed(5), torch.Generator().manual_seed(5)
    g, m = _run_m(prog, 256, gen)
    g_c, _ = _run_m(prog_c, 256, gen_c)
    assert torch.allclose(g[5], m[4] * g_c[5], rtol=1e-10, atol=1e-14) and torch.equal(g[0], g_c[0])
    rows = [z[6] ** 4, (z[6] * z[3]) ** 2, zc[5] ** 4]
    limit = np.array([row.mean() for row in rows] + [0.0])
    limit_var = np.array([row.var() / samples for row in rows] + [0.0])
    a, b = np.mean(np.tanh(z[3]) ** 2), np.mean((z[2] * (1 - np.tanh(z[3]) ** 2)) ** 2)
    stats, scaled = {}, {}
    for n, seeds in ((256, 240), (1024, 160), (1536, 120)):
        gen = torch.Generator().manual_seed(700 + n)
        rows, pivots = [], []
        for _ in range(seeds):
            g, m = _run_m(prog, n, gen)
            rows.append(_zero_derivative_stats(g, m))
            pivots.append(math.sqrt(m[5]))                                    # ||x^5||_n: the empirical pivot of use 5
        assert min(pivots) > 0.0
        stats[n] = np.array(rows)
        scaled[n] = np.mean(pivots) * math.sqrt(n)
        # sqrt(n) pivot -> sqrt(a b) |N(0, 1)|: mean sqrt(2 a b / pi), variance a b (1 - 2 / pi), a mean over the seeds
        band = bands.gaussian_mean(seeds, math.sqrt(a * b * (1 - 2 / math.pi)), tests=3)
        # power: no shrinkage after n = 256 puts the scaled mean at n = 1536 10.5 sd off the limit
        assert abs(scaled[n] - math.sqrt(2 * a * b / math.pi)) < band, (n, scaled)
    _assert_converges(stats, limit, limit_var=limit_var)


# ----- a spiky Gram-Schmidt direction (the case `netsor_moment_master_rank_opp` does not cover) ----------------------

PHI_K0 = math.exp(-0.3 ** 2 / 2) / math.sqrt(2 * math.pi)          # standard normal density at the tent centre K0 = 0.3


def _tent_input(z, delta):
    return z + np.maximum(delta - np.abs(z - 0.3), 0.0)


def _tent_residual(z):
    """Input y1 = z (iid N(0, 1)), y2 = z + tent(z - K0) with tent(t) = max(0, delta - |t|), delta = |ms(z) - 1| (a
    moment m -> m* = 1): returns delta and the unit-ms Gram-Schmidt direction of y2 against y1, 0 when the pivot is 0
    (0⁻¹ = 0; the tent hits no entry)."""
    delta = abs(np.mean(z * z) - 1)
    y2 = _tent_input(z, delta)
    res = y2 - np.mean(z * y2) / np.mean(z * z) * z
    pivot = math.sqrt(np.mean(res * res))
    return delta, (res / pivot if pivot > 0 else np.zeros_like(res))


def _mul(mat, v):
    return (mat @ v.astype(mat.dtype)).astype(np.float64)


def _tent_x3(h1, h2):
    """The input x^3 of the forward use 2 (the program's third G-var): reads h^1, h^2 and the amplified difference."""
    return np.tanh(h1) * h1 + h2 + 20.0 * (h2 - h1)


def _tent_program(a, z, frozen):
    """The G-vars h^1 = A^T y1, h^2 = A^T y2 (transposed uses), g^3 = A x^3 (forward use reading h^1, h^2 and the
    amplified difference), h^4 = A^T (relu(g^3) h^2) (transposed use reading a nice vector); frozen: m = m*, tent 0."""
    y2 = _tent_input(z, 0.0 if frozen else abs(np.mean(z * z) - 1))
    h1, h2 = _mul(a.T, z), _mul(a.T, y2)
    g3 = _mul(a, _tent_x3(h1, h2))
    return [h1, h2, g3, _mul(a.T, np.maximum(g3, 0.0) * h2)]


def test_spiky_gram_schmidt_direction_has_growing_fourth_moment_while_g_vars_stay_bounded():
    """Gram-Schmidt of y2 against y1 gives the residual tent - (small projection), whose normalised direction q has
    mean q^4 = n sum tent^4 / (sum tent^2)^2 = 9 / (10 phi(K0) delta) for the many (n delta phi) entries it hits
    (integrate tent over the density phi(K0)); delta = |ms(z) - 1| with sqrt(n) delta ~ sqrt(2) |N(0, 1)| exactly,
    so mean q^4 grows like n^(1/2): the median ratio between n = 8000 and 500 is 4 (the median of 1/delta; its relative
    error over 400 draws, about 6%, is far below the margin to 3). The G-vars stay bounded: h^1, h^2 given the inputs
    are iid N(0, ms), so (1/n) sum h^4 -> 3 with n Var = 96 (rows) + 72 (3 ms^2 fluctuates); g^3, h^4 have the law of
    the frozen program (m = m*, no tent: the limit row map), compared by seed means with their sample standard errors."""
    medians = {}
    for n in (500, 8000):
        rng = np.random.default_rng(n)
        q4, pred = [], []
        for _ in range(400):
            delta, q = _tent_residual(rng.standard_normal(n))
            q4.append(np.mean(q ** 4))
            if np.any(q):
                pred.append(np.mean(q ** 4) * 10 * PHI_K0 * delta / 9)
        medians[n] = np.median(q4)
        assert abs(np.mean(pred) - 1) < bands.mean(pred, tests=2), (n, np.mean(pred))
    assert medians[8000] > 3 * medians[500], medians
    stats, frozen_stats = {}, {}
    for n, seeds in ((500, 24), (2000, 12), (4000, 6)):
        rows, frozen_rows = [], []
        for seed in range(seeds):
            rng = np.random.default_rng((n, seed))
            a = rng.standard_normal((n, n), dtype=np.float32) / np.float32(math.sqrt(n))   # float32: n = 4000 in 64 MB
            z = rng.standard_normal(n)
            rows.append([np.mean(h ** 4) for h in _tent_program(a, z, frozen=False)])
            frozen_rows.append([np.mean(h ** 4) for h in _tent_program(a, z, frozen=True)])
        stats[n], frozen_stats[n] = np.array(rows), np.array(frozen_rows)
        err = np.abs(stats[n][:, :2].mean(axis=0) - 3.0)
        assert np.all(err <= 5 * math.sqrt(168 / (n * seeds))), (n, stats[n][:, :2].mean(axis=0))
        se = np.sqrt((stats[n].var(axis=0, ddof=1) + frozen_stats[n].var(axis=0, ddof=1)) / seeds)
        assert np.all(np.abs(stats[n].mean(axis=0) - frozen_stats[n].mean(axis=0)) <= 5 * se)


def _tent_zdot(a, z):
    """The coefficient of the Z-dot term `zdot` (Lean: tensor_engine/claims/no_rank.py `ZdotMom`,
    Proofs/Programs/NoRank/Zdot.lean) of the spiky direction t = 1 (transposed use of y2) read by the later opposite use
    k = 2 (forward, input x3), exactly as defined: <a_1, x3>_n q_1 with q_1 the <.,.>_n-unit Gram-Schmidt direction of y2
    and a_1 the executed answer `ansStep` = projOut_opp(A^T q_1); no earlier direction is forward, so nothing is
    projected out of a_1. Returns q_1, the coefficient <a_1, x3>_n, its Cauchy-Schwarz bound sqrt(ms(a_1) ms(x3)),
    <a_1, a_1>_n, the pivot L_11, delta and max |h2 - sum L_1s a_s| (the answer identity)."""
    delta, q = _tent_residual(z)
    y2 = _tent_input(z, delta)
    a1 = _mul(a.T, q)                                                # A^T q_1 = W^T q_1 / sqrt(n)
    q0 = z / math.sqrt(np.mean(z * z))
    l10 = np.mean(y2 * q0)
    l11 = math.sqrt(np.mean((y2 - l10 * q0) ** 2))
    h1, h2 = _mul(a.T, z), _mul(a.T, y2)
    # the revealed column h^2 = A^T y2 = L_10 a_0 + L_11 a_1 (a_0 = A^T q_0, no opposite earlier direction): a_1 is the answer
    drift = np.max(np.abs(h2 - l10 * _mul(a.T, q0) - l11 * a1))
    x3 = _tent_x3(h1, h2)
    return dict(q=q, coef=np.mean(a1 * x3), bound=math.sqrt(np.mean(a1 * a1) * np.mean(x3 * x3)), aa=np.mean(a1 * a1),
                l11=l11, delta=delta, drift=drift)


# x3 = tanh(h1) h1 + 21 h2 - 20 h1 with h1 = c a_0 (c = sqrt(ms z) -> 1), h2 = L_10 a_0 + L_11 a_1 (L_10 -> 1), so
#   <a_1, x3>_n = 21 L_11 <a_1, a_1>_n + R,  R = <a_1, g(a_0)>_n,  g(a_0) = tanh(c a_0) c a_0 + (21 L_10 - 20 c) a_0.
# Given z, a_0 and a_1 are independent N(0, I_n) (orthonormal q_0, q_1), so sqrt(n) R | a_0 is exactly N(0, ms(g(a_0))) and
# sqrt(n) R -> N(0, E g^2), g(a_0) -> tanh(Z) Z + Z; the cross term is odd, E g^2 = 1 + E Z^2 tanh^2 Z (quadrature).
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(200)
ZDOT_G2 = 1 + float(np.sum(_WEIGHTS * _NODES ** 2 * np.tanh(_NODES) ** 2) / np.sum(_WEIGHTS))
# L_11^2 = ||tent - projection||_n^2 -> (2/3) phi(K0) delta^3 (tent^2 integrates to 2 delta^3 / 3 at density phi(K0)) and
# sqrt(n) delta -> sqrt 2 |N(0, 1)|, so sqrt(n) L_11 = n^(-1/4) sqrt(2 phi(K0) / 3) (sqrt(n) delta)^(3/2) -> 0 like n^(-1/4).
# Upper envelope: the 6-sigma value of |N(0, 1)| (chi^2_n's upper tail is heavier than Gaussian: Wilson-Hilferty puts 6 sigma
# at 5.4 for n = 500, tail 4e-8 per draw).
L11_ENVELOPE = math.sqrt(2 * PHI_K0 / 3) * (6 * math.sqrt(2)) ** 1.5


def _zdot_checks(scaled_r, scaled_l11):
    """The derived checks on the scaled remainder sqrt(n) R and on sqrt(n) L_11, per width (seeds N): the mean of sqrt(n) R
    within 5 sigma of 0 (sigma = sqrt(E g^2 / N)), its sample variance within 5 sigma of E g^2 (chi-square variance
    E g^2 sqrt(2 / (N - 1)); the excess kurtosis from the O(n^(-1/2)) fluctuation of ms(g) is negligible), and every
    sqrt(n) L_11 below n^(-1/4) L11_ENVELOPE. Returns three lists of booleans, one per width."""
    widths = sorted(scaled_r)
    seeds = {n: len(scaled_r[n]) for n in widths}
    mean_ok = [abs(scaled_r[n].mean()) <= 5 * math.sqrt(ZDOT_G2 / seeds[n]) for n in widths]
    var_ok = [abs(scaled_r[n].var(ddof=1) - ZDOT_G2) <= 5 * ZDOT_G2 * math.sqrt(2 / (seeds[n] - 1)) for n in widths]
    l11_ok = [bool(np.all(scaled_l11[n] <= L11_ENVELOPE / n ** 0.25)) for n in widths]
    return mean_ok, var_ok, l11_ok


def test_spiky_direction_zdot_term_has_bounded_fourth_moment():
    """In the spike program (direction spiky as asserted above) the Z-dot term of the spiky direction t = 1 (q_1 above),
    read by the later opposite use k = 2, is <a_1, x3>_n q_1 (`_tent_zdot`). Its fourth moment is (coefficient)^4 mean
    q_1^4 <= (coefficient)^4 n (mean q^2 = 1 gives q_i^2 <= n), so ZdotMom holds here once the coefficient is
    O(n^(-1/2)); it is observed to hold here where the direction bounds fail, not proved to be a weaker hypothesis. The
    coefficient is decomposed as 21 L_11 <a_1, a_1>_n + R (comment above): sqrt(n) R -> N(0, E g^2 = 1.758) and
    sqrt(n) L_11 -> 0 like n^(-1/4) (`_zdot_checks`; both limits are derived from the program, nothing is fitted to a
    run). Observed over 1000 / 80 / 40 draws at n = 500 / 2000 / 4000 (deterministic seeds): mean of sqrt(n) R 0.001 /
    -0.065 / -0.065 (sigma 0.042 / 0.15 / 0.21), sample variance 1.60 / 1.61 / 1.19 (sigma 0.079 / 0.28 / 0.40); sqrt(n)
    L_11 median 0.10 / 0.046 / 0.084 and maximum 1.19 / 0.80 / 0.35 against the envelope 2.6 / 1.9 / 1.6. Over four seed
    offsets every statistic stayed within 2.1 sigma of its limit (limit 5) and the maxima at least 2.1 times below the
    envelope. The scaled coefficient sqrt(n) |<a_1, x3>_n| (90% quantile 7.9 / 6.7 / 5.3) is dominated at n = 500 by
    the slowly decaying bias 21 sqrt(n) L_11 <a_1, a_1>_n, so no absolute bound on it is asserted. The term's fourth
    moment (1/n) sum_i (<a_1, x3>_n q_1,i)^4 has median 8.0e-3 / 3.5e-4 / 2.1e-4 (flat to noisy from 2000 to 4000, not
    asserted as a trend). The negative control puts the Cauchy-Schwarz bound sqrt(ms(a_1) ms(x3)) behind the direction
    bounds in the coefficient's place: sqrt(n) times it grows like sqrt(n) (mean of sqrt(n) R_cs 26 / 54 / 80), 620 /
    370 / 380 sigma from 0, so the mean and the variance checks reject it at every width. The
    answer identity h^2 = L_10 a_0 + L_11 a_1 holds to float32 matvec error (< 1e-4, measured about 5e-6), so a_1 is
    the executed answer."""
    scaled_r, scaled_r_cs, scaled_l11, coefs, terms = {}, {}, {}, {}, {}
    for n, seeds in ((500, 1000), (2000, 80), (4000, 40)):
        draws = []
        for seed in range(seeds):
            rng = np.random.default_rng((n, seed))
            a = rng.standard_normal((n, n), dtype=np.float32) / np.float32(math.sqrt(n))
            draw = _tent_zdot(a, rng.standard_normal(n))
            assert draw["drift"] < 1e-4, (n, seed, draw["drift"])
            draws.append(draw)
        rn = math.sqrt(n)
        bias = [21 * d["l11"] * d["aa"] for d in draws]
        scaled_r[n] = np.array([rn * (d["coef"] - b) for d, b in zip(draws, bias)])
        scaled_r_cs[n] = np.array([rn * (d["bound"] - b) for d, b in zip(draws, bias)])
        scaled_l11[n] = np.array([rn * d["l11"] for d in draws])
        coefs[n] = np.array([rn * abs(d["coef"]) for d in draws])
        terms[n] = np.array([np.mean((d["coef"] * d["q"]) ** 4) for d in draws])
        assert np.all(terms[n] <= coefs[n] ** 4 / n * (1 + 1e-9))                       # (coef q)^4 mean <= coef^4 n
    mean_ok, var_ok, l11_ok = _zdot_checks(scaled_r, scaled_l11)
    assert all(mean_ok) and all(var_ok) and all(l11_ok), (mean_ok, var_ok, l11_ok)
    mean_ok_cs, var_ok_cs, l11_ok_cs = _zdot_checks(scaled_r_cs, scaled_l11)           # negative control
    assert not any(mean_ok_cs) and not any(var_ok_cs) and all(l11_ok_cs), (mean_ok_cs, var_ok_cs, l11_ok_cs)
