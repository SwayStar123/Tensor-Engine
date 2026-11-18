"""Settles the xrow_opt.log disagreements (optimal-P residual by moments > conditional MC at large |q|): recompute the same
conditional expectation E[(1 - Z P(Z))^2 X | q] for row t = 3 (4 keys, centred rank 3) by tensor Gauss-Hermite quadrature
in the 3 nonzero eigen-directions (n_gh nodes per dim, refined), with P from the moment solve."""
import numpy as np
from common import check, summary, R_of
from headlaw import EPS, cov_C, SameRow, central_from_raw

R = R_of(cov_C(32), EPS)
t = 3
sr = SameRow(R, t, kmax=8)
w, V = np.linalg.eigh(sr.A)
keep = w > 1e-12
w, V = w[keep], V[:, keep]
for r2 in (8.0, 26.0, 50.0):
    M, m = sr.moments(r2)
    for n in (3, 4):
        c = [central_from_raw(M, m, k) for k in range(2 * n + 1)]
        G = np.array([[c[i + j] - 2 * c[i + j + 1] + c[i + j + 2] for j in range(n)] for i in range(n)], dtype=float)
        b = np.array([c[j] - c[j + 1] for j in range(n)], dtype=float)
        x = np.linalg.solve(G, b)
        vals = []
        for ngh in (40, 80, 120):
            z, wz = np.polynomial.hermite_e.hermegauss(ngh)
            wz = wz / wz.sum()
            Zg = np.stack(np.meshgrid(*([z] * len(w)), indexing="ij"), -1).reshape(-1, len(w))
            W = np.prod(np.stack(np.meshgrid(*([wz] * len(w)), indexing="ij"), -1).reshape(-1, len(w)), 1)
            g = (Zg * np.sqrt(w * r2 / 64)) @ V.T
            y = np.exp(g) / (t + 1)
            Z = y.sum(1)
            X = np.einsum("nu,uv,nv->n", y, sr.Rp, y)
            v = 1 - Z / m
            e = 1 - sum(x[j] * (1 - v) * v ** j for j in range(n))
            vals.append(W @ (e * e * X))
        q = float(sr.moments(r2)[0][0]) * 0 + float(c[0] - 2 * b @ x + x @ G @ x)
        print(f"|q|^2={r2} n={n}: moments {q:.6e}; GH 40/80/120 nodes: " + ", ".join(f"{v:.6e}" for v in vals))
        check(f"|q|^2={r2} n={n}: moment value equals converged GH quadrature (rel 1e-4)", abs(q - vals[-1]) <= 1e-4 * abs(vals[-1]) + 1e-14,
              f"rel diff {(q - vals[-1]) / vals[-1]:.1e}")
summary()
