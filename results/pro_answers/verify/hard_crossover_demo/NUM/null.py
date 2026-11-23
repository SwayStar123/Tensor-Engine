"""The statistic's null at the operating point: the law's own model (token-collision Gaussian inputs, independent
Gaussian cotangents, one sign step), read by the same estimator as `first_step.py`. Prints, per fan, the seeds' mean
and sd of log(measured / predicted) for the law and for three wrong predictions the statistic must reject.

    python null.py TOKENS VOCAB SEEDS
"""
import math
import sys

import torch

from first_step import kernels
from law import action, inv_p

T, vocab, seeds = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
torch.set_default_dtype(torch.float64)
base = None
for n in (32, 64, 128, 256, 512, 1024, 2048):
    logs = {"law": [], "plug-in (no 1/n)": [], "P = T (no collisions)": [], "limit (coherent from the base)": []}
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = min(n, 256)
        x = torch.randn(vocab, n)[torch.randint(0, vocab, (T,))]
        d = torch.randn(T, m)
        change = float((torch.sign(d.T @ x) @ x.T).pow(2).mean().sqrt())
        s, inv = kernels(x, d)
        row = {"n": n, "inv_p": inv}
        if base is None:
            base = (n, change)
        logs["law"].append(math.log(change / action(n, s, inv_p(row))))
        logs["plug-in (no 1/n)"].append(math.log(change / action(n, s, inv)))
        logs["P = T (no collisions)"].append(math.log(change / action(n, s, 1 / T)))
        logs["limit (coherent from the base)"].append(math.log(change / (base[1] * n / base[0])))
    line = [f"n={n:5d}"]
    for key, v in logs.items():
        t = torch.tensor(v)
        line.append(f"{key}: {float(t.mean()):+.4f} sd {float(t.std()):.4f}")
    print(" | ".join(line), flush=True)
