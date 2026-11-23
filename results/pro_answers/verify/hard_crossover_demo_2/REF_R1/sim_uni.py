"""Token read on the counted unigram table (V = 49,774 nonzero of 50,304), fixed Gaussian features, Adam, demo schedule.
Targets: iid on all tokens (R1's case) or only on the K most frequent tokens (zero elsewhere).
Usage: python sim_uni.py <K or all> <tau> [T] [P]"""
import sys
from functools import lru_cache
import numpy as np
import sim

SP = "<scratch>"
p = np.load(f"{SP}/work/DATA/unigram.npy").astype(float)
p = np.sort(p[p > 0])[::-1]
p /= p.sum()
V = len(p)
WID = [128, 256, 512, 1024]
NMAX = max(WID)
m = 8


@lru_cache(maxsize=1)
def full(seed):
    return np.random.default_rng(seed).standard_normal((V, NMAX))


K = sys.argv[1]
tau = float(sys.argv[2])
T = int(sys.argv[3]) if len(sys.argv) > 3 else 256
P = int(sys.argv[4]) if len(sys.argv) > 4 else 512
mask = None if K == "all" else (np.arange(V) < int(K)).astype(float)[None]
A = sim.targets(m, V, 0, mask)
print(f"target energy share on top-128 tokens: {(A[:, :128]**2 * p[:128]).sum() / (A**2 * p).sum():.3f}")
sim.run(p, A, lambda n, sd: full(sd)[:, :n], WID, "adam", T, P, tau, list(range(5)), lo=-6, hi=8,
        label=f"unigram K={K}")
