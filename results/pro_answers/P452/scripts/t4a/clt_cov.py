"""T4a: covariance check of the two-point term k1.  Cov(sqrt(n)(f1 - f1lim), sqrt(n)(q11 - 1)) and
Cov(sqrt(n) f1, sqrt(n) mean(x1^3)) from executed networks vs theory (with and without k1).
Theory: k1 tabulated on a grid in z (x0 = L z), outer sample 10^6. Seeds fixed below.
Usage: python3 clt_cov.py n reps
"""
import sys
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from clt_outer import CM, C12, ETA, TH0, EPS_LIST, dtanh, psi_pop, rows, pop_H, Y

L = np.linalg.cholesky(CM)


def theory(rng):
    grid = np.linspace(-5.5, 5.5, 67)
    Mi = 60_000
    e1i, e2i, vi = rng.standard_normal((3, Mi))
    h1i, _, rhoi = rows(e1i, e2i, vi, TH0)
    out = {}
    for eps in EPS_LIST:
        psii = psi_pop(rhoi, eps)
        ai = -ETA * vi * dtanh(h1i - ETA * psii)
        tab = np.empty((grid.size, grid.size))
        for a, za in enumerate(grid):
            for b, zb in enumerate(grid):
                x0 = L @ np.array([za, zb])
                g = rhoi @ x0
                q = np.sign(g) if eps == 0 else g / (np.abs(g) + eps)
                tab[a, b] = np.mean(ai * (q * x0[0] - psii))
        k1f = RegularGridInterpolator((grid, grid), tab, bounds_error=False, fill_value=None)
        M = 2_000_000
        e1, e2, v = rng.standard_normal((3, M))
        f1lim = pop_H(TH0, eps, e1, e2, v).mean()
        J = np.zeros(5)
        for l in range(5):
            d = np.zeros(5)
            d[l] = 1e-3
            J[l] = (pop_H(TH0 + d, eps, e1, e2, v).mean() - pop_H(TH0 - d, eps, e1, e2, v).mean()) / 2e-3
        N = 1_000_000
        z = rng.standard_normal((N, 2))
        x0 = z @ L.T
        v0, a0, b0 = rng.standard_normal((3, N))
        h10, h20, rho0 = rows(a0, b0, v0, TH0)
        H_0 = v0 * np.tanh(h10 - ETA * psi_pop(rho0, eps))
        IFth = np.stack([x0[:, 0] ** 2 - 1, x0[:, 0] * x0[:, 1] - C12, x0[:, 1] ** 2 - 1,
                         v0 * np.tanh(h10), v0 * np.tanh(h20)], 1)
        k1 = k1f(np.clip(z, -5.5, 5.5))
        IF0 = H_0 - f1lim + IFth @ J
        g1, g2 = x0[:, 0] ** 2 - 1, x0[:, 0] ** 3
        out[eps] = (f1lim, (IF0 + k1).var(), IF0.var(), np.mean((IF0 + k1) * g1), np.mean(IF0 * g1),
                    np.mean((IF0 + k1) * g2), np.mean(IF0 * g2))
    return out


def executed(n, reps, rng):
    res = {eps: np.empty((reps, 3)) for eps in EPS_LIST}
    for r in range(reps):
        x = rng.standard_normal((n, 2)) @ L.T
        v = rng.standard_normal(n)
        W = rng.standard_normal((n, n)) / np.sqrt(n)
        h = W @ x
        chi = (v[:, None] * np.tanh(h)).mean(0) - Y
        G = (chi[None, :] * v[:, None] * dtanh(h)) @ x.T
        for eps in EPS_LIST:
            Q = np.sign(G) if eps == 0 else G / (np.abs(G) + eps)
            f1 = np.mean(v * np.tanh(h[:, 0] - ETA * (Q @ x[:, 0]) / n))
            res[eps][r] = (f1, np.mean(x[:, 0] ** 2), np.mean(x[:, 0] ** 3))
    return res


if __name__ == "__main__":
    n, reps = int(sys.argv[1]), int(sys.argv[2])
    th = theory(np.random.default_rng(99))
    ex = executed(n, reps, np.random.default_rng(5000 + n))
    for eps in EPS_LIST:
        f1lim, v, v0, c1, c10, c2, c20 = th[eps]
        a = np.sqrt(n) * (ex[eps] - np.array([f1lim, 1.0, 0.0]))
        C = np.cov(a.T)
        se = lambda i: np.sqrt(C[0, 0] * C[i, i] / reps)
        print(f"eps={eps}: theory Var {v:.4f} (no k1 {v0:.4f}); Cov(f1,q11) {c1:.4f} (no k1 {c10:.4f}); "
              f"Cov(f1,m3) {c2:.4f} (no k1 {c20:.4f})")
        print(f"   executed n={n} reps={reps}: mean {a[:, 0].mean():+.4f}, Var {C[0, 0]:.4f}, "
              f"Cov(f1,q11) {C[0, 1]:.4f} (se {se(1):.4f}), Cov(f1,m3) {C[0, 2]:.4f} (se {se(2):.4f})")
