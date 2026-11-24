"""Focus 1: final loss against base lr for the pair with the embedding trained (pair_engine.py), to read the optimum's shape.
Usage: pair_curves.py <A|B> <frozen|trained> seeds"""
import sys

import numpy as np

sys.argv, args = [sys.argv[0], "none"], sys.argv[1:]
import pair_engine as pe  # noqa: E402

key, mode, seeds = args[0], args[1], int(args[2])
a = pe.targets(key)
grid = np.arange(-8.0, 2.01, 0.5)
print(f"{mode} {key}: final population loss by log2 base lr " + " ".join(f"{o:+5.1f}" for o in grid))
for width in pe.WIDTHS:
    for seed in range(seeds):
        with np.errstate(all="ignore"):
            losses = [pe.final_loss(width, seed, o, mode, a) for o in grid]
        print(f"  n={width:3d} s{seed}: " + " ".join(f"{x:5.3f}" if np.isfinite(x) and x < 10 else "  inf" for x in losses)
              + f"   argmin {grid[int(np.nanargmin(losses))]:+.1f}", flush=True)
