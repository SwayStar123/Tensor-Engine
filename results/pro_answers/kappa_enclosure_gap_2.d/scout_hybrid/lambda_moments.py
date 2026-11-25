"""Normaliser inflation by position: Lambda_{t,j} = E[(E ms_t / (ms_t + eps))^(j/2)] (j derivatives of the output
RMSNorm at position t relative to a constant statistic), j = 1, 2, 4, 8, eps = 1e-6, C = I, one row of 32 positions,
GDN and KDA heads (mixer.py). j = 2 / 4 / 8 are the factors of E Z, E Z^2 (first order) and E Z2^2 (second order)
at t >= 1 (t = 0 receives half as many derivatives: 1 / 2 / 4). Pathwise proxy only, not a bound."""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mixer import heads

eps, T, H, batches = 1e-6, 32, 2000, 20
for kind in ("gdn", "kda"):
    rng = np.random.default_rng(3)
    ms = np.concatenate([heads(H, np.eye(T), rng, kind, eps)[1] for _ in range(batches)])
    m = ms.mean(0)
    print(f"{kind}: {len(ms)} heads; t, E ms_t, P(ms_t <= eps), Lambda_t for j = 1, 2, 4, 8")
    for t in (0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 31):
        r = m[t] / (ms[:, t] + eps)
        lam = [np.mean(r ** (j / 2)) for j in (1, 2, 4, 8)]
        print(f"  t={t:2d} {m[t]:.2e} {np.mean(ms[:, t] <= eps):.4f}  " + " ".join(f"{x:9.3g}" for x in lam))
