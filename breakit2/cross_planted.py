"""Target 1: the 64 x 64 cross independent-entry law (row arm 0.2, column arm 0.27, corner 1e-4) planted in the MLP's
W_h1. Check's verdict vs the truth (corner j_00 by CRN central differences through the same executed step)."""
import sys
import time

import torch

from common import _cross, _drawn, crn_quotient, mean_susceptibility, model_step, summary

n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sd = _cross(n)
factor = torch.diag(sd.flatten())
model = _drawn(n, factor)
t0 = time.time()
found = mean_susceptibility(model, seeds=seeds)
print("check", n, summary(found), f"{time.time() - t0:.0f}s", flush=True)
step, shape, _ = model_step(model)
corner = torch.zeros(shape, dtype=torch.float64)
corner[0, 0] = 1
q, se = crn_quotient(step, shape, factor, 0.0, corner, 20000)
print(f"truth corner j_00*rms = {q:.4f} +- {se:.4f} (z {q / se:.1f})", flush=True)
