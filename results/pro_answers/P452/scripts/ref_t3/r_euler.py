"""Referee check of T3 Prop 3.3's instance list: readout of a block ending relu -> RMSNorm, with a frozen linear first
layer x = U xi, y = relu(x)/rms(relu(x)), f = <R, y>/n, R trained by sign descent, labels +-1, B = 1, FB.
Antipodal pair xi2 = -xi1 (positive probability under nu = uniform{e1, -e1}): kappa(xi2, xi1) = E[y2 1[y1>0]] = 0,
and f_1(xi2) = <R0, y2>/n exactly (sign(y1) = 1[x1>0] is disjoint from supp y2), so rho_2 = O_P(n^-1/2) at every t.
Non-antipodal control xi2 = e2 gives rho_2 -> nonzero.
"""
import numpy as np


def run(n, xi1, xi2, l1, l2, t, seed):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, len(xi1)))
    R = rng.standard_normal(n)
    feat = lambda xi: np.maximum(U @ xi, 0) / np.sqrt(np.mean(np.maximum(U @ xi, 0) ** 2))
    y1 = feat(xi1)
    chi1 = R @ y1 / n - l1
    R = R - t * np.sign(chi1 * y1)
    y2 = feat(xi2)
    chi2 = R @ y2 / n - l2
    dy = chi2 * R
    return (y2 @ dy / n) / (np.sqrt(np.mean(y2 ** 2)) * np.sqrt(np.mean(dy ** 2)))


e = np.eye(2)
for n in [10_000, 1_000_000]:
    anti = [run(n, e[0], -e[0], 1.0, 1.0, 0.3, s) for s in range(3)]
    orth = [run(n, e[0], e[1], 1.0, 1.0, 0.3, s) for s in range(3)]
    print(f"n={n}: antipodal rho_2 = {np.round(anti, 5)}; orthogonal rho_2 = {np.round(orth, 4)}")
