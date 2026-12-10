"""Referee: executed networks for T4a §6's model with fresh seeds; Cov(sqrt(n) f1, sqrt(n) mean g(x)) for four test
functions, against if_quad.py's quadrature theory (values copied from if_quad.out) with and without the two-point term k1.
Usage: python3 exec_cov.py n reps"""
import sys
import numpy as np

C12, Y, ETA = 0.5, np.array([1.0, -0.5]), 1.0
LC = np.linalg.cholesky(np.array([[1.0, C12], [C12, 1.0]]))
THEORY = {  # from if_quad.out: f1_lim, Var IF, then (with k1, without k1) per test function
    0.5: (0.18605, 0.3294, [(0.1116, -0.1387), (0.0512, -0.0543), (0.1251, -0.2756), (-0.0148, -0.0212)]),
    0.0: (0.30088, 0.3336, [(0.1082, -0.2020), (0.0554, -0.0791), (0.1067, -0.3694), (-0.0230, -0.0231)]),
}
NAMES = ["x1^2", "|x1|", "x1^2 x2^2", "sign(x1) x2"]


def gvals(x):
    return np.array([np.mean(x[:, 0] ** 2), np.mean(np.abs(x[:, 0])), np.mean(x[:, 0] ** 2 * x[:, 1] ** 2),
                     np.mean(np.sign(x[:, 0]) * x[:, 1])])


n, reps = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(777000 + n)
res = {eps: np.empty((reps, 5)) for eps in THEORY}
for r in range(reps):
    x = rng.standard_normal((n, 2)) @ LC.T
    v = rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    h = W @ x
    chi = (v[:, None] * np.tanh(h)).mean(0) - Y
    G = (chi[None, :] * v[:, None] * (1 - np.tanh(h) ** 2)) @ x.T
    gv = gvals(x)
    for eps in THEORY:
        Q = np.sign(G) if eps == 0 else G / (np.abs(G) + eps)
        res[eps][r, 0] = np.mean(v * np.tanh(h[:, 0] - ETA * (Q @ x[:, 0]) / n))
        res[eps][r, 1:] = gv
for eps, (f1, var, covs) in THEORY.items():
    a = np.sqrt(n) * res[eps]
    a[:, 0] -= np.sqrt(n) * f1
    C = np.cov(a.T)
    print(f"eps={eps} n={n} reps={reps}: mean {a[:, 0].mean():+.4f} (se {a[:, 0].std() / np.sqrt(reps):.4f}), "
          f"Var {C[0, 0]:.4f} (theory {var:.4f}, se {C[0, 0] * np.sqrt(2 / reps):.4f})")
    for i, name in enumerate(NAMES):
        se = np.sqrt(C[0, 0] * C[i + 1, i + 1] / reps)
        c, c0 = covs[i]
        print(f"   Cov(f1, {name}) = {C[0, i + 1]:+.4f} (se {se:.4f}); theory {c:+.4f} [z {(C[0, i + 1] - c) / se:+.1f}],"
              f" without k1 {c0:+.4f} [z {(C[0, i + 1] - c0) / se:+.1f}]")
