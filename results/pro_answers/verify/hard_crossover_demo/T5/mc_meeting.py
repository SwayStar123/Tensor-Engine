"""Seeded MC of the sign meeting on a token-collision Gram (the conformance test's shape, specified in REPORT.md 5).
A sign step U = sign(G), G = D^T X over K uses, X rows = Gaussian embedding rows of iid tokens (law p), D iid N(0,1)
cotangents (independent targets). In-batch action A^2 = (1/m) mean_q ||U x_q||^2 against n<s>(1 + (2/pi)(n-1)/P_eff),
1/P_eff = 1/K + (1 - 1/K) sum p^2 (the population collision Gram: the realised Gram's 1/n fluctuation is the law's
n-term, not part of P_eff). First run (kept in mc_meeting_first.out) wrongly added (1 - sum p^2)/n to 1/P_eff and failed."""
import math, sys
import numpy as np

def run(law, K, n, m=32, draws=40, seed=0):
    rng = np.random.default_rng(seed)
    V = len(law)
    vals = []
    for _ in range(draws):
        tok = rng.choice(V, size=K, p=law)
        E = rng.standard_normal((V, n))
        X = E[tok]                         # K x n
        D = rng.standard_normal((K, m))    # cotangents
        U = np.sign(D.T @ X)               # m x n
        Y = U @ X.T                        # m x K: U x_q at every in-batch use
        vals.append((Y ** 2).mean() / (X ** 2).mean())   # (1/m) mean_q ||U x_q||^2 / <s>
    vals = np.array(vals)
    return vals.mean(), vals.std(ddof=1) / math.sqrt(len(vals))

def law_pred(law, K, n):
    p2 = float((law ** 2).sum())
    inv = 1 / K + (1 - 1 / K) * p2
    return n * (1 + 2 / math.pi * (n - 1) * inv), 1 / inv

def wrong_pred(law, K, n):      # negative control: P_eff = K (collisions ignored)
    inv = 1 / K
    return n * (1 + 2 / math.pi * (n - 1) * inv)

V = 64
uniform = np.full(V, 1 / V)
zipf = np.arange(1, V + 1) ** -1.1
zipf /= zipf.sum()
for name, law in (("uniform", uniform), ("zipf1.1", zipf)):
    for K, n in ((256, 64), (256, 256), (256, 1024)):
        mc, se = run(law, K, n)
        pred, peff = law_pred(law, K, n)
        print(f"{name:8s} K={K} n={n:5d} P_eff={peff:7.2f} h={math.pi*peff/2-1:7.2f}  MC {mc:10.2f} +- {se:6.2f}"
              f"  law {pred:10.2f} (z={(mc-pred)/se:+.2f})  P_eff=K control {wrong_pred(law,K,n):10.2f} "
              f"(z={(mc-wrong_pred(law,K,n))/se:+.1f})")
