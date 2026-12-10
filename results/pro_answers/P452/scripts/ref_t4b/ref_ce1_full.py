"""Referee: CE1 executed as a full n x n network (explicit W, explicit sign(G) matrix), independent of t4b/ce1_log.py.
Regression slope of sqrt(n) f2^(1) on zeta = sqrt(n) f2^(0); compare with t4b table (n=1000: -0.401 (0.031))."""
import sys
import numpy as np
rng = np.random.default_rng(424242)
silu = lambda x: x / (1 + np.exp(-x))
dsilu = lambda x: (1 / (1 + np.exp(-x))) * (1 + x * (1 - 1 / (1 + np.exp(-x))))
n, reps = int(sys.argv[1]), int(sys.argv[2])
z, o = np.empty(reps), np.empty(reps)
for r in range(reps):
    s1, s2 = rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / np.sqrt(n)
    R = rng.standard_normal(n)
    h1, h2 = W @ s1, W @ s2
    f1, f2 = R @ silu(h1) / n, R @ silu(h2) / n
    c1, c2 = f1 - 1.0, f2 - 0.0
    # dL/dW_ij = sum_u chi_u (1/n) R_i psi'(h_u,i) s_u,j
    G = np.outer(c1 * R * dsilu(h1), s1) + np.outer(c2 * R * dsilu(h2), s2)
    W1 = W - np.sign(G) / n
    z[r] = np.sqrt(n) * f2
    o[r] = np.sqrt(n) * (R @ silu(W1 @ s2) / n)
slope = np.cov(z, o)[0, 1] / np.var(z, ddof=1)
se = np.std(o - slope * z, ddof=2) / (np.std(z) * np.sqrt(reps))
print(f"n={n} reps={reps}: slope={slope:.3f} (se {se:.3f}), sd={o.std():.3f}, mean={o.mean():.3f}")
