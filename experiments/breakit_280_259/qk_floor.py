"""Check #259's stated CV floor (~0.04) of `qk_bottleneck` (heads growing at order-1 scores, q / k reading a normalised
fixed-size embedding): executed CV over inits at widths beyond the PR's 64 / 256, with a bootstrap SE per width, and
the `heads` regime (no shared draw) as the concentrating null."""
import sys
import numpy as np
import torch
from tests import test_attend_gate as T

case, widths, seeds = sys.argv[1], [float(w) for w in sys.argv[2].split(",")], int(sys.argv[3])
T.SEEDS = seeds
for w in widths:
    tokens = torch.arange(T.SEQ).reshape(1, -1)
    ms = []
    for seed in T.hashed_seeds(seeds, 23):
        torch.manual_seed(seed)
        with torch.no_grad():
            _, rec = T.model(case, w)(tokens, record=True)
        ms.append(rec["merge"][0][0].pow(2).mean(-1).numpy())
    ms = np.array(ms)[:, 1:]
    rng = np.random.default_rng(0)
    boot = [(s.std(0) / s.mean(0)).mean() for s in (ms[rng.integers(0, len(ms), len(ms))] for _ in range(500))]
    print(f"{case} width {w:g}: CV {(ms.std(0) / ms.mean(0)).mean():.4f} (bootstrap SE {np.std(boot):.4f})", flush=True)
