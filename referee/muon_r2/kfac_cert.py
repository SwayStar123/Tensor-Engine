"""P116 (28), the per-entry certificate for independent-entry / K-FAC laws, implemented at 64x64 and 256x256.
J is diagonal in the law's eigenbasis (8); one map evaluation per draw gives every entry's score Z_ij Phi_ij.
Two radii per entry, union bound over d entries at level alpha: P116's (M1 = 121/100 worst case), and a
variance-adaptive empirical-Bernstein radius (Maurer-Pontil) on the same truncated scores. Laws: isotropic (positive),
and the independent-entry cross law of `cross_law.py`, whose corner j_00 is negative (the P91 two-arm mechanism).
A check that could fail: on a negative law the certificate must not certify, and the refutation side must fire."""
import math
import sys

import numpy as np

from cross_law import cross
from p102_cubic import phi

M1, T, ALPHA = 1.21, 6.0, 0.05


def scores(sd, N, rng, chunk):
    """Per entry: mean and variance of the truncated score Z Phi 1{|Z| <= T} / sigma_ij, and the corner's draws."""
    m, n = sd.shape
    s1, s2, done = np.zeros((m, n)), np.zeros((m, n)), 0
    while done < N:
        k = min(chunk, N - done)
        z = rng.standard_normal((k, m, n))
        x = z * np.where(np.abs(z) <= T, 1.0, 0.0) * phi(z * sd) / sd
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
        done += k
    mean = s1 / N
    return mean, np.maximum(s2 / N - mean ** 2, 0) * N / (N - 1)


def radii(sd, var, N):
    d = sd.size
    ell = math.log(2 * d / ALPHA)
    bias = M1 * math.sqrt(2 / math.pi) * math.exp(-T * T / 2) / sd
    p116 = M1 / sd * (math.sqrt(2 * ell / N) + 4 * T * ell / (3 * N)) + bias
    b = 2 * M1 * T / sd                                     # range of one truncated score
    eb = np.sqrt(2 * var * ell / N) + 7 * b * ell / (3 * (N - 1)) + bias
    return p116, eb


def law(kind, n):
    return np.ones((n, n)) if kind == "isotropic" else cross(n)


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    n = int(sys.argv[1])
    for N in map(int, sys.argv[2].split(",")):
        for kind in ("isotropic", "cross"):
            sd = law(kind, n)
            mean, var = scores(sd, N, rng, chunk=max(1, min(N, 4_000_000 // (n * n))))
            p116, eb = radii(sd, var, N)
            rms = math.sqrt((sd ** 2).sum())
            margin = (mean * rms)
            i = np.unravel_index(np.argmin(mean - eb), mean.shape)
            verdict = lambda r: ("certified positive" if (mean - r).min() > 0 else
                                 "refuted" if (mean + r).min() < 0 else "inconclusive")
            print(f"{n}x{n} {kind} N={N}: j_00*rms={margin[0, 0]:+.3f} "
                  f"min j*rms={margin.min():+.3f} median={np.median(margin):+.3f}; corner radius*rms P116={p116[0, 0] * rms:.2f} "
                  f"EB={eb[0, 0] * rms:.3f}; bulk radius*rms P116={p116[-1, -1] * rms:.2f} EB={eb[-1, -1] * rms:.3f}; "
                  f"P116: {verdict(p116)}; EB: {verdict(eb)}", flush=True)
