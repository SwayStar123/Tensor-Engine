"""Split of the Maurer-Pontil kernel radius r = sqrt(2 V L / N) + 7 W L / (3 (N - 1)) into its N^-1/2 and N^-1 parts at the
rope states (N = 4e5), per block. Usage: python3 .../r_split.py."""
import math
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P, LOG = 32, math.log(2 * 20000 / 1e-3)
for layer in range(4):
    st = torch.load(os.path.join(HERE, f"state_rope_l{layer}.pt"))
    n, c = st["n"], st["C"]
    width = c.clone()
    for i in (slice(0, P), slice(P, 64)):
        for j in (slice(0, P), slice(P, 64)):
            width[i, j] = c[i, j].cummax(0).values.cummax(1).values
    a = (2 * st["att_var"] * LOG / n).sqrt()
    b = 7 * width * LOG / (3 * (n - 1))
    for name, sl in (("SS", (slice(0, P), slice(0, P))), ("HS", (slice(P, 64), slice(0, P)))):
        print(f"l{layer} {name}: N = {n}: mean sqrt-term {a[sl].mean():.3e}, mean 1/N-term {b[sl].mean():.3e}"
              f" (share of r mean {b[sl].mean() / (a[sl] + b[sl]).mean():.3f}); |r|_F^2 share SS+HH (whole matrix) "
              f"{((st['r'][:P, :P] ** 2).sum() + (st['r'][P:, P:] ** 2).sum()) / (st['r'] ** 2).sum():.3f}")
