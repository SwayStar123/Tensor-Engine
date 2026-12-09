# Example K, alpha = 0: finite-n gap of the row form (t = 0.2) per branch at n = 1e6 and 4e6, against the exact limit.
# The branch-correlated bias is O(n^-1/2 / t) (conditioning on sigma = sign <y0, dy0> tilts the init law), so it halves.
import sys
import numpy as np
from math import sqrt, pi
from kink import exact, rowsim

c = sqrt(2 / pi)
beta, b, t, nseeds = float(sys.argv[1]), float(sys.argv[2]), 0.2, int(sys.argv[3])
ex = {s: exact(t, beta, 0.0, b, c, sig=s)[0] / t for s in (1.0, -1.0)}
for n in (1000000, 4000000):
    runs = [rowsim(n, t, beta, 0.0, b, sd) for sd in range(nseeds)]
    for s in (1.0, -1.0):
        v = np.array([r for r, s_ in runs if s_ == s]) / t
        print(f"beta={beta} b={b} n={n} sigma={s:+.0f}: {v.mean():.5f} +- {v.std() / sqrt(len(v)):.5f} ({len(v)} seeds);"
              f" exact {ex[s]:.5f}; gap {v.mean() - ex[s]:+.5f}", flush=True)
