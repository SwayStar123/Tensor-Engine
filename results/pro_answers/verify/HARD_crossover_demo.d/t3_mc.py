"""T3.2's count law for one stream writer feeding the head, isotropic case (numpy Monte Carlo).

Writer W (m x n) steps by -sign(G), G = sum_p (R^T e_p) x_p^T, readout R (V x m) Gaussian, e_p = 1/V - onehot(t_p),
inputs x_p Gaussian and independent over P positions, targets uniform. In-batch logit change dZ_q = R sign(G) x_q.
Claim: E|dZ|^2 over its incoherent value (independent signs) is
    R = 1 + c (n-1)/P + c (m-1)/V_eff + c (m-1)(n-1)/Q_eff,  c = 2/pi,  V_eff = V (T3.3),  Q_eff = P V (the answer: heuristic).
Control that must fail: the law without its last (joint) term.
"""
import math

import numpy as np

C = 2 / math.pi


def measure(n, m, P, V, seed, draws=200):
    rng = np.random.default_rng(seed)
    ratios = []
    for _ in range(draws):
        R = rng.standard_normal((V, m))
        X = rng.standard_normal((P, n))
        targets = rng.integers(0, V, size=P)
        E = np.full((P, V), 1 / V)
        E[np.arange(P), targets] -= 1
        U = np.sign((E @ R).T @ X)                      # m x n
        change = X @ U.T @ R.T                          # P x V
        random = X @ np.sign(rng.standard_normal((m, n))).T @ R.T
        ratios.append(((change ** 2).sum(), (random ** 2).sum()))
    a, b = np.array(ratios).T
    value = a.mean() / b.mean()
    se = value * math.sqrt((a.std() / a.mean()) ** 2 + (b.std() / b.mean()) ** 2) / math.sqrt(draws)
    return value, se


for n, m, P, V in ((16, 16, 32, 64), (64, 64, 32, 64), (128, 128, 32, 64), (64, 64, 64, 256), (128, 32, 48, 96)):
    value, se = measure(n, m, P, V, seed=n + m + P)
    full = 1 + C * (n - 1) / P + C * (m - 1) / V + C * (m - 1) * (n - 1) / (P * V)
    control = full - C * (m - 1) * (n - 1) / (P * V)
    print(f"n {n} m {m} P {P} V {V}: measured {value:.3f} +- {se:.3f} | law {full:.3f} (z {(value - full) / se:+.1f})"
          f" | control without the joint term {control:.3f} (z {(value - control) / se:+.1f})")
