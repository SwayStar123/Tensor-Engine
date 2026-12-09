"""Exact-law sampler of the counterexample program (no n x n matrix).

Given z (independent of W): v = W^T z has iid N(0, |z|^2/n) entries, and
g = W x = z <v,x>/|z|^2 + P_z^perp G x with G an independent copy of W
(conditioning on the linear observation z^T W = v^T). So
g = c z + P_z^perp xi,  xi ~ N(0, (|x|^2/n) I) independent.
Reports medians over seeds of (1/n) sum g^q and the limit value.
"""
import sys
import numpy as np
from math import sqrt, log, comb

def sample(n, seed, tn, which, gam=0.25):
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(n)
    z = np.maximum(u - tn, 0.0)
    zz = z @ z
    v = rng.standard_normal(n) * sqrt(zz / n)
    if which == "CE2":
        x = np.sign(rng.standard_normal(n) ** 3 + v)
    else:
        x = np.sign(v) * np.abs(v) ** gam
    xi = rng.standard_normal(n) * sqrt((x @ x) / n)
    if zz > 0:
        xi -= z * (z @ xi) / zz
        g = z * ((v @ x) / zz) + xi
    else:
        g = xi
    c = (v @ x) / zz if zz > 0 else 0.0
    sx2 = (x @ x) / n
    dfact = {0: 1, 2: 1, 4: 3, 6: 15}
    pred = [sum(comb(q, k) * c ** (q - k) * np.mean(z ** (q - k)) * sx2 ** (k // 2) * dfact[k]
                for k in range(0, q + 1, 2)) for q in (2, 4, 6)]
    return np.count_nonzero(z), [float(np.mean(g ** q)) for q in (2, 4, 6)], [float(np.mean(g ** q)) / p for q, p in zip((2, 4, 6), pred)]

if __name__ == "__main__":
    seeds = 20
    for which, lim in (("CE2", (1, 3, 15)), ("CE1", (0, 0, 0))):
        print(f"{which}: limit (m2, m4, m6) = {lim}")
        for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6, 10 ** 7):
            tn = sqrt(log(n))
            rs = [sample(n, 7919 * n + k, tn, which) for k in range(seeds)]
            cnt = np.median([r[0] for r in rs])
            m = np.median(np.array([r[1] for r in rs]), axis=0)
            rat = np.median(np.array([r[2] for r in rs]), axis=0)
            print(f"  n=1e{int(round(log(n, 10)))} t={tn:.3f} count={cnt:8.1f} m2={m[0]:.4f} m4={m[1]:10.4g} m6={m[2]:10.4g} | m_q/pred_q: {rat[0]:.3f} {rat[1]:.3f} {rat[2]:.3f}",
                  flush=True)
