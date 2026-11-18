"""Unit check of demo_proxy27's per-node recursion against a Monte-Carlo of the vector frozen-Adam recursion."""
import numpy as np
import demo_proxy27 as p
from demo_common import BETAS
rng = np.random.default_rng(0)
lam = np.array([1e-3, 1e-2, 0.1, 1.0, 5.0]); h = rng.normal(size=5); sz = np.abs(rng.normal(size=5))
c = 0.05
R, Rb, Rn = p.risk(c, (lam, h ** 2), [(lam, sz ** 2)])
runs, b = 20000, BETAS[0]
y = np.zeros((runs, 5)); m = np.zeros((runs, 5))
for t, s in enumerate(p.SCHED):
    k = c * s / (1 - b ** (t + 1))
    m = b * m + (1 - b) * (h + lam * y + sz * rng.normal(size=(runs, 5)))
    y = y - k * m
L = (y * h).sum(1) + 0.5 * (lam * y * y).sum(1)
print(f"recursion {R:.5f} (bias {Rb:.5f}, noise {Rn:.5f}) vs MC {L.mean():.5f} +- {L.std()/np.sqrt(runs):.5f}")
print("PASS" if abs(R - L.mean()) < 3 * L.std() / np.sqrt(runs) else "FAIL")
