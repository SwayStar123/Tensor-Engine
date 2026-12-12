"""Numeric checks for Proofs/Programs/Stein.lean and Proofs/Programs/UsedOnceMaster.lean (area Programs).

  * `stein_gaussianReal`: E[Z f(Z)] = v E[f'(Z)] for Z ~ N(0, v) (Monte Carlo, several f and v).
  * `stein_stdPi`: E[xi_j f(xi)] = E[d_j f(xi)] for xi ~ N(0, I_k).
  * `zdot_stein` (Yang's Z-dot formula): in the limit of the stage-3 test programs (backprop through a 2-layer
    tanh MLP at init, class FwdThenBwd; `_prog_t` / `_limit_t` of tests/test_claims_programs.py, which compute
    `Programs.thetaStar` by Monte Carlo), the Z-dot coefficient b*_t = E[Z_s x~^t(Z)] / E[x~^s(Z)^2] equals
    E[d x~^t / d xi_s] / a*_s, the expected derivative of the backward input with respect to the forward output
    Z_s = a*_s xi_s (derivatives by torch autograd through the limit map `Programs.phiT`). "reuse" (loss
    1/2 |h|^2): b* = sigma of the backward use (`zdot_of_input_eq_out`) and a nonzero b* for W0^T; "fresh"
    (fresh readout): every expected derivative vanishes, so GIA holds (`zdot_eq_zero_iff`).
  * K4 (`limStage_used_once`, `integral_limStage_used_once`): for a used-once program the Cholesky limit
    (`limStage` of the limit Gram matrix, the reuse theorem's presentation) is diagonal with diagonal
    sqrt(progVar) (the used-once theorem's variance recursion), and the executed program at large width matches.
CPU, float64.
"""
import math

import numpy as np
import torch

from tensor_engine import torch_ops
from tests import bands
from tests.cached import cache
from tests.quadrature import normal_nodes
from tests.test_claims_programs import _limit_t, _prog_t

D = torch.float64


# ----- Stein's identity -------------------------------------------------------------------------------

def test_stein_univariate_monte_carlo():
    """E[Z f(Z)] = v E[f'(Z)], Z ~ N(0, v): f differentiable with polynomially bounded f, f'."""
    rng = np.random.default_rng(0)
    funcs = [
        (np.tanh, lambda x: 1 - np.tanh(x) ** 2),
        (lambda x: x ** 3, lambda x: 3 * x ** 2),
        (np.sin, np.cos),
        (lambda x: np.log1p(np.exp(x)), lambda x: 1 / (1 + np.exp(-x))),   # softplus, derivative sigmoid
    ]
    for v in (0.5, 1.0, 2.5):
        z = math.sqrt(v) * rng.standard_normal(4_000_000)
        for f, df in funcs:
            lhs = z * f(z)
            rhs = v * df(z)
            diff = lhs - rhs                      # same samples: the difference has mean 0
            band = bands.mean(diff, tests=len(funcs) * 3)
            assert abs(diff.mean()) < band, (v, diff.mean(), band)
    # v = 0 (Dirac case of the Lean statement): both sides are 0
    assert 0.0 * np.tanh(0.0) == 0.0 * (1 - np.tanh(0.0) ** 2)


def test_stein_univariate_quadrature():
    """The same identity by Gauss-Hermite quadrature (deterministic, near machine precision)."""
    x, w = normal_nodes(120)
    for v in (0.3, 1.0, 4.0):
        z = math.sqrt(v) * x
        # polynomials and sin (entire, fast-converging) to ~machine precision; tanh (poles at i pi/2) to 1e-5
        for f, df, tol in [(lambda t: t ** 5, lambda t: 5 * t ** 4, 1e-9), (np.sin, np.cos, 1e-9),
                           (np.tanh, lambda t: 1 - np.tanh(t) ** 2, 1e-5)]:
            assert abs(np.sum(w * z * f(z)) - v * np.sum(w * df(z))) < tol * max(1.0, v ** 3)


def test_stein_multivariate_monte_carlo():
    """E[xi_j f(xi)] = E[d_j f(xi)], xi ~ N(0, I_3), f(xi) = tanh(xi_0 + 2 xi_1) xi_2 + xi_0 xi_1^2."""
    gen = torch.Generator().manual_seed(1)
    xi = torch.randn(2_000_000, 3, generator=gen, dtype=D, requires_grad=True)
    f = torch.tanh(xi[:, 0] + 2 * xi[:, 1]) * xi[:, 2] + xi[:, 0] * xi[:, 1] ** 2
    (grad,) = torch.autograd.grad(f.sum(), xi)
    for j in range(3):
        diff = (xi[:, j] * f - grad[:, j]).detach().numpy()
        band = bands.mean(diff, tests=3)
        assert abs(diff.mean()) < band, (j, diff.mean(), band)


# ----- Yang's Z-dot formula on the stage-3 test programs ----------------------------------------------

def _limit_map_torch(kind, theta, xi):
    """Z = phiT k theta xi (Programs.phiT) in torch: Z_t = b_t x~^s(Z) + a_t xi_t, s the forward use of t's matrix."""
    mat, tr, sig, inputs = _prog_t(kind)
    n = xi.shape[1]
    z = []
    for k in range(len(mat)):
        a, b = theta[k]
        new = a * xi[k]
        part = [s for s in range(k) if mat[s] == mat[k]]
        if tr[k] and part:
            s = part[0]
            new = new + b * sig[s] * inputs(z, s, n, torch)
        z.append(new)
    return z


def _zdot_check(kind, tests, samples=2_000_000):
    """For each transposed use t with forward partner s: (b*_t, E[d x~^t / d xi_s] / a*_s,
    E[Z_s x~^t] and a*_s E[d x~^t / d xi_s] on the same samples), the band (``tests`` of them asserted) of the expected
    derivative, and the per-sample numerator and denominator of b*_t's estimator E[Z_s x~^t] / E[x~^s^2]."""
    mat, tr, sig, inputs = _prog_t(kind)
    theta, _ = _limit_t(kind)
    gen = torch.Generator().manual_seed(11)
    xi = torch.randn(len(mat), samples, generator=gen, dtype=D, requires_grad=True)
    z = _limit_map_torch(kind, theta, xi)
    out = []
    for t in range(len(mat)):
        part = [s for s in range(t) if mat[s] == mat[t]]
        if not (tr[t] and part):
            continue
        s = part[0]
        x_t = sig[t] * inputs(z, t, samples, torch)              # x~^t(Z(xi)) = limIn t
        (grad,) = torch.autograd.grad(x_t.sum(), xi, retain_graph=True)
        dfds = grad[s].detach().numpy()                          # d x~^t / d xi_s, per sample
        a_s = theta[s][0]
        num = (z[s] * x_t).detach().numpy()                       # Z_s x~^t(Z)
        den = (sig[s] * inputs(z, s, samples, torch)).detach().numpy() ** 2
        out.append(dict(t=t, s=s, b=theta[t][1], pred=dfds.mean() / a_s, num=num, den=den, stein=a_s * dfds,
                        pred_band=bands.mean(dfds / a_s, tests)))
    return out


def test_zdot_formula_reuse():
    """Loss 1/2 |g1|^2: b*_2 = E[d x~^2/d xi_1]/a*_1 = sigma_2 = 0.9 exactly (x~^2 = sigma_2 Z_1), and for W0^T
    the Z-dot coefficient is the expected derivative of x~^3 = 1.1 (1 - tanh^2 Z_0) Z_2 through Z_0 = a*_0 xi_0,
    nonzero (GIA fails)."""
    res = _zdot_check("reuse", tests=4)
    assert [r["t"] for r in res] == [2, 3]
    r2, r3 = res
    assert abs(r2["pred"] - 0.9) < 1e-12                          # derivative is the constant 0.9 a*_1
    assert abs(r2["b"] - 0.9) < bands.ratio(r2["num"], r2["den"], 0.9, tests=4)
    assert abs(r3["pred"]) > 0.05                                 # nonzero Z-dot for W0^T
    # two independent estimates of one coefficient: b*'s band about the other (its delta method) beside pred's
    gap = math.hypot(r3["pred_band"], bands.ratio(r3["num"], r3["den"], r3["pred"], tests=4))
    assert abs(r3["b"] - r3["pred"]) < gap, (r3["b"], r3["pred"], gap)
    for r in res:                                                 # Stein numerator, same samples
        diff = r["num"] - r["stein"]
        assert abs(diff.mean()) < bands.mean(diff, tests=4), (r["t"], diff.mean())


def test_zdot_formula_fresh_gia():
    """Fresh readout: every expected derivative E[d x~^t/d xi_s] vanishes, so every b*_t = 0 (GIA holds)."""
    res = _zdot_check("fresh", tests=6)
    assert [r["t"] for r in res] == [3, 4]
    for r in res:
        assert abs(r["pred"]) <= r["pred_band"], (r["t"], r["pred"], r["pred_band"])   # band 0: exactly 0 derivative
        assert abs(r["b"]) < bands.ratio(r["num"], r["den"], 0.0, tests=6)
        diff = r["num"] - r["stein"]
        assert abs(diff.mean()) < bands.mean(diff, tests=6), (r["t"], diff.mean())


# ----- K4: the used-once theorem as a special case ------------------------------------------------------

def _used_once_program():
    """A used-once NETSOR program (every instruction a fresh matrix): g0 = W0 1, g1 = W1 tanh(g0),
    g2 = W2 (g0 tanh(g1)) (skip connection, product), g3 = W3 sin(g2 + g0). phi(k, g, lib) = x^k for k >= 1."""
    sig = (1.0, 1.3, 0.8, 1.1)

    def phi(k, g, lib):
        return [None, lambda: lib.tanh(g[0]), lambda: g[0] * lib.tanh(g[1]), lambda: lib.sin(g[2] + g[0])][k]()
    return sig, phi


LIMIT_SAMPLES = 2_000_000


@cache
def _limits_both_ways(samples=LIMIT_SAMPLES, seed=3):
    """(i) progVar (the used-once recursion, independent Z^m ~ N(0, v_m)) and (ii) the Cholesky limit
    (limStage: rows from the limit Gram matrix of the inputs; off-diagonal entries only for a shared matrix,
    here none), both by Monte Carlo over the same xi."""
    sig, phi = _used_once_program()
    xi = np.random.default_rng(seed).standard_normal((4, samples))
    # (i) progVar: v_k = sigma_k^2 E phi_k(Z)^2 with Z_m = sqrt(v_m) xi_m
    v, z = [], []
    for k in range(4):
        x = np.ones(samples) if k == 0 else phi(k, z, np)
        v.append(sig[k] ** 2 * float(np.mean(x ** 2)))
        z.append(math.sqrt(v[-1]) * xi[k])
    # (ii) limStage: L_kk = sqrt(Gamma_kk - sum of squares of same-matrix entries) = sqrt(Gamma_kk), L_kt = 0
    L = np.zeros((4, 4))
    zz = []
    for k in range(4):
        x = sig[k] * (np.ones(samples) if k == 0 else phi(k, zz, np))
        gram_kk = float(np.mean(x ** 2))
        L[k, k] = math.sqrt(gram_kk)
        zz.append(L[k, : k + 1] @ xi[: k + 1])
    return np.array(v), L


def test_k4_limstage_diagonal_is_sqrt_progvar():
    """limStage of a used-once program is diag(sqrt(progVar)) (`limStage_used_once`)."""
    v, L = _limits_both_ways()
    assert np.allclose(L, np.diag(np.sqrt(v)), rtol=0, atol=1e-12)


def test_k4_executed_program_matches_both_limits():
    """The executed used-once program (torch_ops.linear, sigma/sqrt(n)) at width 4096: the second moments of the
    G-vars match progVar = limStage^2 and the G-vars are uncorrelated (diagonal limit)."""
    sig, phi = _used_once_program()
    v, _ = _limits_both_ways()
    n, seeds = 4096, 24
    gen = torch.Generator().manual_seed(5)
    moments = []
    for _ in range(seeds):
        g = []
        for k in range(4):
            w = torch.randn(n, n, generator=gen, dtype=D)
            x = torch.ones(n, dtype=D) if k == 0 else phi(k, g, torch)
            g.append(torch_ops.linear(x, w, 1, 1, factor=sig[k] / math.sqrt(n)))
        G = torch.stack(g)
        moments.append((G @ G.T / n).numpy())
    m = np.mean(moments, axis=0)
    diagonal = np.array([np.diag(each) for each in moments])
    for k in range(4):
        # the seeds' own spread (the layers' sampling noise compounds along the program), and v's: a product of a
        # Gaussian and a bounded factor has kurtosis at most 3 * 3, the other G-vars' fewer
        band = math.hypot(bands.mean(diagonal[:, k], tests=4), v[k] * bands.second_moment_rel(LIMIT_SAMPLES, 9, tests=4))
        assert abs(m[k, k] - v[k]) < band, (k, m[k, k], v[k], band)
    off = m - np.diag(np.diag(m))
    assert np.abs(off).max() < 0.05 * v.max(), off
