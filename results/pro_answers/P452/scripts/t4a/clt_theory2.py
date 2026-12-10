"""T4a: Var IF for clt_outer.py's model with a large outer sample.
k1 depends on omega_0 only through x0 = L z (z in R^2): tabulated on a grid in z by inner Monte Carlo and
interpolated bilinearly; the 5-d outer expectation uses N = 10^6 points. Seeds fixed below.
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from clt_outer import CM, C12, ETA, TH0, EPS_LIST, dtanh, psi_pop, rows, pop_H

rng = np.random.default_rng(424242)
L = np.linalg.cholesky(CM)
grid = np.linspace(-5.5, 5.5, 89)
Mi = 100_000
e1i, e2i, vi = rng.standard_normal((3, Mi))
h1i, _, rhoi = rows(e1i, e2i, vi, TH0)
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
    H0 = pop_H(TH0, eps, e1, e2, v)
    f1lim = H0.mean()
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
    IF = IF0 + k1
    se = np.sqrt(np.var(IF ** 2) / N)
    print(f"eps={eps}: f1_lim={f1lim:.5f} J={np.round(J, 4)} Var IF={IF.var():.4f} (se {se:.4f}); "
          f"without k1 {IF0.var():.4f}; Var k1 {k1.var():.4f}; mean k1 {k1.mean():+.4f}")
