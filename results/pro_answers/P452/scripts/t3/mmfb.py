"""T3 item 4: MM k = 3 mean-type formula under fresh batches, sign descent (W lr t/n, v lr t*b), relu features.
Prediction: m_2 = t^2 c2* [c12 p_H2(0) P(H1>0|H2=0) + 2 b phi(0) P(H1>0,H2>0)] + O(t^3),
c_lx = E[sign X_l X(x)].  Config xi1 = e1, xi2 = e2, xi* = e2: b=1 -> 0.11842 t^2, b=0 -> 0.02245 t^2.
Fixed batch (xi = e2 thrice): MM's c(b phi(0) + c p(0)/2) = 0.2040 (b=1), 0.0449 (b=0).
"""
import numpy as np


def run(n, xis, xr_in, t, b, seed, flip=False):
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, 2))
    W0 = rng.standard_normal((n, n)) / np.sqrt(n)
    v = rng.standard_normal(n) * (-1 if flip else 1)
    X = [np.maximum(U @ x, 0) for x in xis]
    xr = np.maximum(U @ xr_in, 0)
    W = W0.copy()
    for x in X:
        h = W @ x
        chi = v @ np.maximum(h, 0) / n - 1.0
        GW = chi * np.outer(v * (h > 0), x)
        gv = chi * np.maximum(h, 0)
        W -= (t / n) * np.sign(GW)
        v = v - t * b * np.sign(gv)
    return ((W - W0) @ xr).mean()


e1, e2 = np.eye(2)
for b, pf, pfix in [(1.0, 0.11842, 0.2040), (0.0, 0.02245, 0.0449)]:
    for t in [0.1, 0.2]:
        fb = [0.5 * (run(2500, [e1, e2], e2, t, b, s) + run(2500, [e1, e2], e2, t, b, s, True)) for s in range(6)]
        fx = [0.5 * (run(2500, [e2, e2], e2, t, b, s) + run(2500, [e2, e2], e2, t, b, s, True)) for s in range(6)]
        print(f"b={b} t={t}: FB m_2/t^2 = {np.mean(fb) / t**2:.4f} +- {np.std(fb, ddof=1) / np.sqrt(6) / t**2:.4f} (pred {pf}); "
              f"fixed m_2/t^2 = {np.mean(fx) / t**2:.4f} +- {np.std(fx, ddof=1) / np.sqrt(6) / t**2:.4f} (MM {pfix})")
