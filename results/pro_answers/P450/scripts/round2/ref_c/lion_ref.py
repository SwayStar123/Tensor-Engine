# Referee: Prop M4 at finite n with the full n x n matrix and torch-style Lion (relu, frozen readout b = 0).
# Checks the exact finite-n identity mean(h_j - h_0) = j t mean(|x|) mean(sign(v) 1[h0 > 0]) (given sign chi_l < 0),
# hence sqrt(n)-scale fluctuation only; contrast with sign descent; and how long chi_l stays negative.
import numpy as np
from math import sqrt
def run(n, t, steps, seed, kind, b1=0.9, b2=0.99, y=1.0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    W = rng.standard_normal((n, n)) / sqrt(n)
    v = rng.standard_normal(n)
    h0 = W @ x
    m = np.zeros((n, n))
    out, chis = [], []
    for j in range(1, steps + 1):
        h = W @ x
        chi = v @ np.maximum(h, 0) / n - y
        chis.append(chi)
        g = np.outer(chi * v * (h > 0) / n, x)
        if kind == "lion":
            u = np.sign(b1 * m + (1 - b1) * g)
            m = b2 * m + (1 - b2) * g
        else:
            u = np.sign(g)
        W = W - (t / n) * u
        out.append(np.mean(W @ x - h0))
    ident = [j * t * np.mean(np.abs(x)) * np.mean(np.sign(v) * (h0 > 0)) for j in range(1, steps + 1)]
    return np.array(out), np.array(ident), np.array(chis)
for kind in ("lion", "sign"):
    for t in (0.1, 0.5):
        res = [run(2000, t, 4, s, kind) for s in range(6)]
        m = np.array([r[0] for r in res])
        idd = np.array([r[1] for r in res])
        print(f"{kind} t={t}: mean(h_j-h0), j=1..4: {np.round(m.mean(0), 5)} +- {np.round(m.std(0)/sqrt(6), 5)}; "
              f"max |m - identity| = {np.abs(m - idd).max():.2e}; chi_l in [{min(r[2].min() for r in res):.3f}, {max(r[2].max() for r in res):.3f}]", flush=True)
