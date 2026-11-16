"""P94 referee: (10.1)-(10.2) and (10.5) by direct simulation of the Nesterov filter over drifting means.

mu_{t-j} = mu - j d (8x8, Sigma = I, eps = 0). Filter input: sum_j w_j (mu_{t-j} + xi_{t-j}), lags 0..T. Compared with
F(rho_T (mu - tau_T d)) sampled from the exact law, and with the first-order bias -rho tau J d.
"""
import math

import numpy as np

from referee.p94.response import phi


def check(name, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    assert ok, name


rng = np.random.default_rng(5)
n = 40_000
u = np.random.default_rng(0).standard_normal((8, 8))
u /= np.linalg.norm(u)
dvec = rng.standard_normal((8, 8))
dvec -= np.einsum("ij,ij->", dvec, u) * u                       # drift with a component across u ...
dvec = 0.6 * dvec / np.linalg.norm(dvec) + 0.8 * u             # ... and along it
for beta, T, amp, drift in ((0.95, 400, 0.08, 0.002), (0.95, 30, 0.08, 0.004), (0.5, 60, 0.3, 0.25)):
    w = np.array([1 + beta] + [beta ** (j + 1) for j in range(1, T + 1)])
    c, v = w.sum(), (w ** 2).sum()
    tau = (np.arange(T + 1) * w).sum() / c
    mu, d = amp * u, drift * dvec
    direct = np.zeros((8, 8))
    for _ in range(n // 2000):                                # the filter itself, lag by lag
        acc = np.zeros((2000, 8, 8))
        for j, wj in enumerate(w):
            acc += wj * (mu - j * d + rng.standard_normal((2000, 8, 8)))
        direct += phi(acc).sum(0)
    direct /= n
    g = rng.standard_normal((n, 8, 8))
    law = phi(c * (mu - tau * d) + math.sqrt(v) * g).mean(0)  # (10.2): c (mu - tau d) + sqrt(v) G
    no_drift = phi(c * mu + math.sqrt(v) * g).mean(0)
    se = phi(g).std(0).max() / math.sqrt(n) * math.sqrt(2)
    diff = np.abs(direct - law).max()
    effect = np.abs(no_drift - law).max()
    check(f"(10.2) beta={beta} T={T}", diff < 5 * se < effect, f"max|direct - F(rho(mu - tau d))| = {diff:.2e}, 5 se = {5 * se:.1e}, "
          f"tau_T = {tau:.3f}, drift effect (must exceed 5 se) = {effect:.2e}")
    rho = c / math.sqrt(v)
    j = np.einsum("bij,bij->", phi(g[:20000]), g[:20000]) / (20000 * 64)
    lin = -rho * tau * j * d                                   # first-order bias (J = j I, isotropic)
    rel = np.linalg.norm((law - no_drift) - lin) / np.linalg.norm(lin)
    print(f"INFO  first-order bias -rho tau J d vs exact difference (common G): relative mismatch {rel:.3f}, "
          f"rho*|mu| = {rho * amp:.3f}, rho*tau*|d| = {rho * tau * drift:.3f}")
