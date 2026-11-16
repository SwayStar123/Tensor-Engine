"""One width of the P114 executed-network sweep: per seed pair (R, -R) on shared hidden weights (pair means i.i.d.),
every listed group and optimizer's per-pair statistics from net.Net.measure. Saves logs/raw/<arch>_<n>_<seed>.npz."""
import os
import sys
import numpy as np
import torch
from net import Net

ARCH = {"attn": (["attn"], ["0.q", "0.k", "0.v", "0.o"]),
        "gdn": (["gdn"], ["0.q", "0.k", "0.v", "0.b", "0.a", "0.g", "0.o"]),
        "swiglu": (["swiglu"], ["0.gate", "0.val", "0.down"]),
        "mlp": (["mlp", "mlp"], ["0.up", "1.down"])}
OPTS = ("sgd", "sign", "adam")
E0 = 0.03                                    # eps_A = E0 / n, about the median |g| of every group (n |g| ~ 0.01-0.07)

arch, n, seeds, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
torch.set_num_threads(1)
blocks, groups = ARCH[arch]
S = 16
acc = {}
for i in range(seeds // S):
    net = Net(blocks, n, S, seed=10 ** 6 * seed + 1000 * n + i)
    R = net.R.clone()
    for g in groups:
        for opt in OPTS:
            outs = []
            for sgn in (1, -1):
                net.R = sgn * R
                outs.append({k: v.detach().numpy() for k, v in net.measure(g, opt, E0).items()})
            for k in outs[0]:
                acc.setdefault(f"{g}|{opt}|{k}", []).append(0.5 * (outs[0][k] + outs[1][k]) if k not in ("T", "f")
                                                            else np.stack([outs[0][k], outs[1][k]], 1))
os.makedirs("logs/raw", exist_ok=True)
np.savez_compressed(f"logs/raw/{arch}_{n}_{seed}.npz", **{k: np.concatenate(v) for k, v in acc.items()})
print(arch, n, seeds, "done", flush=True)
