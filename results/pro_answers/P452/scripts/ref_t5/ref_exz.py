"""Referee P452 T5, Ex Z: with eps_n = n^-3/4 (sqrt(n) eps -> 0, so the proposal predicts an undamped in-law step, but
n eps -> inf) the step-1 update of alpha is damped: |Q| -> 0, with sign law P(Q > 0) -> 1/2 + asin(rho)/pi = 0.70483."""
import numpy as np

rho = 0.6
for n in (2000, 20000, 200000):
    eps = n ** -0.75
    q = []
    for s in range(3000):
        rng = np.random.default_rng(40_000 + s)
        R, a, b = rng.standard_normal((3, n))
        u = rho * a + np.sqrt(1 - rho ** 2) * b
        g = np.mean(R * a) * np.mean(R * u)          # chi0 = f0 (target 0) times (1/n)<R, u>
        q.append(g / (abs(g) + eps))
    q = np.array(q)
    print(f"n={n:>6d}: median |Q| {np.median(np.abs(q)):.4f}, P(Q>0) {np.mean(q > 0):.4f} (limit 0.7048);"
          f" sqrt(n) eps = {np.sqrt(n) * eps:.2f}, n eps = {n * eps:.3f}")
