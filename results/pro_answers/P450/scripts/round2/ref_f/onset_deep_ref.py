"""Referee: deep linear onset (Thm 2.2) in the asymptotic regime |f0| << eps, L = 1 (f = v^T W h0 / n), all layers
trained, implicit rank-one updates (W_t x = W_0 x + sum_s c_s g_s (h_s . x)/n), float32 W_0, n up to 16384.
kappa* = eta_U + eta_W + eta_v = r + 1. Reports tau - ln(eps/|f0|)/ln r (should be O(1), n-stable)."""
import numpy as np
rng = np.random.default_rng(21)
r, eps = 1.5, 0.05
eta = (r + 1) / 3
for n, reps in [(1024, 200), (4096, 60), (16384, 16)]:
    dev, nev = [], 0
    for _ in range(reps):
        W0 = (rng.standard_normal((n, n), dtype=np.float32) / np.float32(np.sqrt(n)))
        h0 = rng.standard_normal(n)
        v = rng.standard_normal(n)
        G, H, Cs = [], [], []                    # W_t = W0 - sum_s Cs[s] * G[s] H[s]^T / n
        def Wx(x):
            y = (W0 @ x.astype(np.float32)).astype(np.float64)
            for g, h, c in zip(G, H, Cs):
                y -= c * g * (h @ x) / n
            return y
        def WTx(x):
            y = (W0.T @ x.astype(np.float32)).astype(np.float64)
            for g, h, c in zip(G, H, Cs):
                y -= c * h * (g @ x) / n
            return y
        f0, tau = None, None
        for t in range(200):
            h1 = Wx(h0)
            f = v @ h1 / n
            f0 = f if f0 is None else f0
            if abs(f) >= eps:
                tau = t
                break
            g0 = WTx(v)
            G.append(v.copy()); H.append(h0.copy()); Cs.append(eta * f)
            v, h0 = v - eta * f * h1, h0 - eta * f * g0
        if tau is None:
            nev += 1
            continue
        dev.append(tau - np.log(eps / abs(f0)) / np.log(r))
    dev = np.array(dev)
    print(f"n={n}: never {nev}/{reps}; tau - ln(eps/|f0|)/ln r: mean {dev.mean():+.3f} sd {dev.std():.3f} "
          f"(se {dev.std()/np.sqrt(len(dev)):.3f}); frac |f0|>=eps excluded? none")
