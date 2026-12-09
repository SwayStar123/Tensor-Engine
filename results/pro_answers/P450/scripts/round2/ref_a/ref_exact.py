"""Referee check of P450 round-2 A, Prop R: independent exact-law sampler.

Differences from the author's ce_exact.py:
  * z is sampled through its support: K ~ Bin(n, 1 - Phi(t)) exceedances, values ~ truncated N(0,1) above t, minus t;
  * the n-independent variant (vi): t = tau(theta') with theta' = N(0,1)/sqrt(n) (the Moment of a third initial vector),
    tau(theta) = sqrt(log+(1/|theta|));
  * fixed thresholds (t = 1 and t = 2.5, no feedback) as controls at the same n.
Exact conditional law (Lemma GC with one left query): v = W^T z ~ N(0, |z|^2/n I) given z; g = c z + P_z^perp G x.
Prints medians over seeds of (1/n) sum g^q, q = 2, 4, 6.
"""
import sys
import numpy as np
from scipy.stats import truncnorm, norm


def one(n, rng, t, which, gam=0.25, m=3):
    k = rng.binomial(n, norm.sf(t))
    z = np.zeros(n)
    if k:
        z[:k] = truncnorm.rvs(t, np.inf, size=k, random_state=rng) - t
    zz = z @ z
    v = rng.standard_normal(n) * np.sqrt(zz / n)
    if which == "CE2":
        u2 = rng.standard_normal(n)
        x = np.sign(np.sign(u2) * np.abs(u2) ** m + v)
    else:
        x = np.sign(v) * np.abs(v) ** gam
    xi = rng.standard_normal(n) * np.sqrt((x @ x) / n)
    if zz > 0:
        c = (v @ x) / zz
        g = c * z + xi - z * (z @ xi) / zz
    else:
        g = xi
    return [float(np.mean(g ** q)) for q in (2, 4, 6)]


def thr(mode, n, rng):
    if mode == "vanish":
        return np.sqrt(np.log(n))
    if mode == "feedback":  # (vi): t = tau(theta'), theta' = mean of an independent N(0,1) vector
        th = rng.standard_normal() / np.sqrt(n)
        return np.sqrt(max(0.0, np.log(1 / abs(th))))
    return float(mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for which in ("CE2", "CE1"):
        for e in (3, 4, 5, 6, 7):
            n = 10 ** e
            rows = []
            for s in range(seeds):
                rng = np.random.default_rng([e, s, 17 if which == "CE2" else 23, sum(map(ord, mode))])
                rows.append(one(n, rng, thr(mode, n, rng), which))
            med = np.median(np.array(rows), axis=0)
            print(f"{mode:8s} {which} n=1e{e} m2={med[0]:.4f} m4={med[1]:10.4g} m6={med[2]:10.4g}", flush=True)
