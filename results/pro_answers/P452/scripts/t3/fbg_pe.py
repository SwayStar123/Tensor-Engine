"""Limit P(E) for fbg.py: E = {sign(y1) y2 < t A(xi1, xi2)}, A = 1 + sqrt(2/pi)(1 + <xi1,xi2>/|xi1|);
fixed batch: xi2 = xi1, y2 = y1 -> E = {|y1| < t A(xi1, xi1)}.  Data: xi ~ N(0, I_3), y ~ N(0, 1)."""
import numpy as np
rng = np.random.default_rng(0)
N = 4_000_000
x1, x2 = rng.standard_normal((N, 3)), rng.standard_normal((N, 3))
y1, y2 = rng.standard_normal(N), rng.standard_normal(N)
n1 = np.linalg.norm(x1, axis=1)
c = np.sqrt(2 / np.pi)
for t in [0.05, 0.2]:
    A12 = 1 + c * (1 + (x1 * x2).sum(1) / n1)
    A11 = 1 + c * (1 + n1)
    print(f"t={t}: FB P(E) = {np.mean(np.sign(y1) * y2 < t * A12):.4f}; fixed P(E) = {np.mean(np.abs(y1) < t * A11):.4f}")
