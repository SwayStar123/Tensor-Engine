"""An independent-entry 'cross' law with a negative corner response at 64x64 and 256x256 (the P91 two-arm mechanism):
row-0 arm total variance u, column-0 arm v (both in the h-decreasing window t in (0.446, 0.5225)), corner c0, bulk w."""
import math
import sys

import numpy as np

from p102_cubic import phi


def cross(n, u=0.2, v=0.27, c0=1e-4, w=None):
    w = 1 - u - v if w is None else w
    var = np.full((n, n), w / (n - 1) ** 2)
    var[0, 1:] = u / (n - 1)
    var[1:, 0] = v / (n - 1)
    var[0, 0] = c0
    return np.sqrt(var)


def corner(sd, N, rng, batch=200):
    n = sd.shape[0]
    vals = []
    for _ in range(N // batch):
        g = rng.standard_normal((batch, n, n)) * sd
        h = 1e-6 * sd[0, 0]
        e = np.zeros((n, n))
        e[0, 0] = h
        vals.append((phi(g + e)[:, 0, 0] - phi(g - e)[:, 0, 0]) / (2 * h))
    v = np.concatenate(vals)
    rms = math.sqrt((sd ** 2).sum())
    return v.mean() * rms, v.std() / math.sqrt(len(v)) * rms


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for n, N in ((64, 4000), (256, 1000)):
        m, se = corner(cross(n), N, rng)
        print(f"cross law {n}x{n} (u=0.2, v=0.27, corner 1e-4, bulk 0.53): j_00*rms = {m:+.3f} +- {se:.3f}", flush=True)
