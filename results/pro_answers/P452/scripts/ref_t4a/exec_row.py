"""Referee: executed networks of T4a §6's model, fresh seeds: Var sqrt(n)(f1 - f1_lim) and Cov with row statistics
mean(v tanh h1), mean(v^2), |W x1|^2/n, against row_cov.out / if_quad.out. Usage: python3 exec_row.py n reps"""
import sys
import numpy as np

C12, Y, ETA = 0.5, np.array([1.0, -0.5]), 1.0
LC = np.linalg.cholesky(np.array([[1.0, C12], [C12, 1.0]]))
TH = {0.5: (0.18605, 0.3294, [0.3139, 0.2450, -0.0271]), 0.0: (0.30088, 0.3336, [0.2794, 0.3009, -0.0943])}
n, reps = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(4242000 + n)
res = {eps: np.empty((reps, 4)) for eps in TH}
for r in range(reps):
    x = rng.standard_normal((n, 2)) @ LC.T
    v = rng.standard_normal(n)
    h = (rng.standard_normal((n, n)) / np.sqrt(n)) @ x
    chi = (v[:, None] * np.tanh(h)).mean(0) - Y
    G = (chi[None, :] * v[:, None] * (1 - np.tanh(h) ** 2)) @ x.T
    s = [np.mean(v * np.tanh(h[:, 0])), np.mean(v ** 2), np.mean(h[:, 0] ** 2)]
    for eps in TH:
        Q = np.sign(G) if eps == 0 else G / (np.abs(G) + eps)
        res[eps][r] = [np.mean(v * np.tanh(h[:, 0] - ETA * (Q @ x[:, 0]) / n))] + s
for eps, (f1, var, covs) in TH.items():
    a = np.sqrt(n) * (res[eps] - np.array([f1, 0, 1, 1]))
    C = np.cov(a.T)
    out = f"eps={eps} n={n} reps={reps}: mean {a[:, 0].mean():+.4f} (se {a[:, 0].std() / np.sqrt(reps):.4f}) " \
          f"Var {C[0, 0]:.4f} (theory {var:.4f}, z {(C[0, 0] - var) / (C[0, 0] * np.sqrt(2 / reps)):+.1f});"
    for i, nm in enumerate(["v tanh h1", "v^2", "h1^2"]):
        se = np.sqrt(C[0, 0] * C[i + 1, i + 1] / reps)
        out += f" Cov({nm}) {C[0, i + 1]:+.4f} vs {covs[i]:+.4f} (z {(C[0, i + 1] - covs[i]) / se:+.1f});"
    print(out)
