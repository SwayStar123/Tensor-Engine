"""P102 referee, (b'): k(u) by its own definition, <E[Phi(G) He3(<u,G>)], u> / (6 j), unbiased Monte Carlo (no
amplitude fit). Rank one: every entry e_i e_j^T at once (exchangeable). j = E<Phi(G), G> / 64 from the same draws."""
import math
import sys

import numpy as np
import torch

from p102_cubic import phi

ALPHA, BETA3 = 0.0044807, -0.0468076


def run(samples, rng, chunk=100000):
    off = torch.randn((8, 8), generator=torch.Generator().manual_seed(0), dtype=torch.float64).numpy()
    dirs = {"rank2 equal": np.diag([1, 1, 0, 0, 0, 0, 0, 0.0]) / math.sqrt(2), "flat": np.eye(8) / math.sqrt(8),
            "harness e": off / np.linalg.norm(off)}
    acc = {k: [] for k in ["rank1", "j", *dirs]}
    for _ in range(samples // chunk):
        g = rng.standard_normal((chunk, 8, 8))
        f = phi(g)
        acc["j"].append(((f * g).sum((-2, -1)) / 64))
        acc["rank1"].append((f * (g ** 3 - 3 * g)).mean((-2, -1)))
        for k, u in dirs.items():
            l = (g * u).sum((-2, -1))
            acc[k].append((f * u).sum((-2, -1)) * (l ** 3 - 3 * l))
    out = {k: np.concatenate(v) for k, v in acc.items()}
    j = out["j"].mean()
    res = {"j": (j, out["j"].std() / math.sqrt(samples))}
    for k in ["rank1", *dirs]:
        x = out[k] / (6 * j)
        res[k] = (x.mean(), x.std() / math.sqrt(samples))
    return res, dirs


if __name__ == "__main__":
    res, dirs = run(int(sys.argv[1]), np.random.default_rng(int(sys.argv[2])))
    mu = math.sqrt(2) * math.exp(math.lgamma(32.5) - math.lgamma(32))
    print(f"j = {res['j'][0]:.6f} +- {res['j'][1]:.6f} (spectral mu_64 T0 / 64 = {mu * 2.155074 / 64:.6f})")
    taus = {"rank1": 1.0} | {k: float((np.linalg.svd(u, compute_uv=False) ** 4).sum()) for k, u in dirs.items()}
    for k, t in taus.items():
        print(f"{k:12s} tau={t:.5f}: Hermite k = {res[k][0]:+.5f} +- {res[k][1]:.5f}; affine (2) = {ALPHA + BETA3 * t:+.5f}")
