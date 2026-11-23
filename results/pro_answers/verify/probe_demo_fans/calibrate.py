"""Calibrate the probe's estimators (stats.py) against laws with known answers, at P = 2^15 positions.

usage: calibrate.py [WIDTH]   (default 256)

1. Gram form = the answer's position-space estimator (TRAIN/kernels.py inbatch_inv_p) on the same data.
2. Null: i.i.d. Gaussian inputs, cotangents independent of inputs and zero-mean: P_eff = P_x = P (above any width),
   rho^2 = 0, P_Gbar undefined (chi = 0 within its SE).
3. Planted K-type law: x_p = e_{k(p)} (K fixed Gaussian vectors, types uniform), d_p = mu_{k(p)} + noise:
   P_x = 1/sum pi_k^2 = K and P_Gbar = K (population gradient spread evenly over K types), P_eff_in -> K for P >> K.
   K = 32 (fan below every probed width) and K = 4096 (above it): the side test must fire both ways.
"""
import math, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
from stats import matrix_stats, inbatch, corr, inv

torch.manual_seed(0)
P, m, Ph = 2 ** 15, 64, 2 ** 14
n = int(sys.argv[1]) if len(sys.argv) > 1 else 256


def law(kind, K=None, sig=1.0):
    E = torch.randn(K, n, dtype=torch.float64) if K else None
    MU = torch.randn(K, m, dtype=torch.float64) * sig if K else None

    def draw(p, mean=True):
        if K is None:
            return torch.randn(p, n, dtype=torch.float64), torch.randn(p, m, dtype=torch.float64)
        k = torch.randint(0, K, (p,))
        return E[k], (MU[k] if mean else 0) + torch.randn(p, m, dtype=torch.float64)
    return draw


def run(draw):
    Xh, _ = draw(Ph)
    Ch = Xh.T @ Xh
    halves, C, wq, ws, sq, ssp = [], 0, 0, 0, 0.0, 0.0
    for i in range(4):
        X, D = draw(P // 2)
        halves.append(D.T @ X)
        if i < 2:                                   # the training batch: two halves
            C = C + X.T @ X
            q = ((X @ Ch) * X).sum(1) / n ** 2
            sp = (X * X).sum(1) / n
            wq, ws = wq + (D * D).T @ q, ws + (D * D).T @ sp
            sq, ssp = sq + float(q.sum()), ssp + float(sp.sum())
            last = (X, D)
    G = halves[0] + halves[1]
    return matrix_stats(G, C, P, halves, Ch, Ph, wq, ws, sq, ssp), last


def position_space(X, D):
    """The answer's kernels.inbatch_inv_p, verbatim in substance (P x P Gram)."""
    S = X @ X.T / n
    s = float(S.diagonal().mean())
    SD = S @ D
    w = (D * SD).sum(0)
    num = (SD ** 2).sum(0)
    return float((num / w).mean()) / (X.shape[0] * s), float(num.sum() / w.sum()) / (X.shape[0] * s)


X, D = torch.randn(3000, n, dtype=torch.float64), torch.randn(3000, m, dtype=torch.float64)
X[:, :8] += 3 * torch.randn(3000, 1, dtype=torch.float64)   # a shared direction, so the check is not trivial
a, b = inbatch(D.T @ X, X.T @ X), position_space(X, D)
print(f"1. Gram form vs position space: row {a[0]:.12g} / {b[0]:.12g}, pool {a[1]:.12g} / {b[1]:.12g}")
assert abs(a[0] - b[0]) < 1e-10 * b[0] and abs(a[1] - b[1]) < 1e-10 * b[1]

keys = ["P_eff_in_row", "P_x", "P_x_unweighted", "rho2", "rho2_se", "chi", "chi_se", "P_G", "P_G_lo", "P_G_hi"]
for label, draw, truth in [("null (iid Gaussian)", law("null"), f"P_eff = P_x = {P} / {Ph}, rho2 = 0, chi = 0"),
                           ("planted K=32", law("k", 32, 0.3), "P_x = P_G = 32, P_eff_in ~ 32"),
                           ("planted K=4096", law("k", 4096, 0.3), "P_x = P_G = 4096, P_eff_in ~ 4096 (P/K = 8)")]:
    print(f"\n2/3. {label}; truth: {truth}")
    for rep in range(3):
        r, _ = run(draw)
        print("   " + "  ".join(f"{k} {r[k]:.4g}" for k in keys))
