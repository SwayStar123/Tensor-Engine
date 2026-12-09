"""Explicit spectra certifying c_{5,r} upper bounds below G's reported values (two-level grid search)."""
import numpy as np
a, b, c = 3.4445, -4.7750, 2.0315
def pK(x, K=5):
    for _ in range(K): x = a * x + b * x**3 + c * x**5
    return x
def cosf(s):
    s = s / np.linalg.norm(s); p = pK(s); return (s @ p) / np.linalg.norm(p)
for r in [2, 3, 4, 8, 16]:
    best = (2, None)
    for k in range(1, r):
        t = np.linspace(1e-5, np.pi / 2 - 1e-5, 400001)
        u = np.cos(t) / np.sqrt(k); v = np.sin(t) / np.sqrt(r - k)
        S = np.vstack([np.repeat(u[None], k, 0), np.repeat(v[None], r - k, 0)]); P = pK(S)
        cs = (S * P).sum(0) / np.linalg.norm(P, axis=0); i = cs.argmin()
        if cs[i] < best[0]: best = (cs[i], (k, u[i], r - k, v[i]))
    k, u, m, v = best[1]
    s = np.array([u] * k + [v] * m)
    print(f"r={r:2d}: cos = {cosf(s):.5f} at {k} x sigma={u:.6f}, {m} x sigma={v:.6f}")
