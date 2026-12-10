"""P452 T5 (referee M3): Model F (frozen readout) with alpha trained by SGD (lr t, eta_hat = 1); c by sign.
Prediction: sqrt(n) rho_k -> (xi B_k v_u + (k-1) eta)/((k-1) sqrt(v_u)), B_k = sum_{m<k} |chi_bar_{m-1}|, so 3 is not in K_S.
Compared per seed with the finite-n xi_n, eta_n plugged in. Seeds fixed."""
import numpy as np
from model_tf import A

t, K = 0.3, 4


def run(n, seed):
    rng = np.random.default_rng(1100 + seed)
    R, u = rng.standard_normal(n), rng.random(n)
    c, alpha, ys = np.zeros(n), 0.0, [np.ones(n)]
    for _ in range(K):
        y = 1 + alpha * u + c
        chi = np.mean(R * y) - 1
        alpha -= t * chi * np.mean(R * u)
        c -= t * np.sign(chi) * np.sign(R)
        ys.append(1 + alpha * u + c)
    b = u - u.mean()
    xi = np.sum(R * u) / np.sqrt(n)
    eta = np.sum(np.sign(R) * b) / np.sqrt(n)
    vu = np.mean(b ** 2)
    out = []
    for k in range(2, K + 1):
        d = ys[k - 1] - ys[0]
        rho = np.mean(d * b) / np.sqrt(np.mean(d ** 2) * vu)
        Bk = sum(abs(l * t * A - 1) for l in range(k - 1))
        pred = (xi * Bk * vu + (k - 1) * eta) / ((k - 1) * np.sqrt(vu))
        out.append((np.sqrt(n) * rho, pred))
    return out


for n in (10 ** 4, 10 ** 5, 10 ** 6):
    rows = [run(n, s) for s in range(12)]
    for i, k in enumerate(range(2, K + 1)):
        z = np.array([r[i][0] for r in rows])
        p = np.array([r[i][1] for r in rows])
        print(f"n={n:>7d} k={k}: max|sqrt(n) rho_k| = {np.abs(z).max():.3f}; max|sqrt(n) rho_k - pred| = {np.abs(z - p).max():.4f}")
