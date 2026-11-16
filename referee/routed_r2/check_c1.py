"""c1 = lim c(F)/F (c1.py) against P106's quoted values, P117 (55), and the sign of (k-1) c1 at A = V = P = 2, kappa = 1."""
import sys
import torch
from c1 import c1_hat

torch.set_num_threads(1)
job = sys.argv[1]
if job == "quoted":
    for args in [(4, 4, 2, 0.5), (2, 4, 2, 0.5), (4, 1, 2, 0.5), (8, 1, 2, 0.5)]:
        m, s = c1_hat(*args, samples=10_000_000, seed=1)
        print("c1", args, f"{m:.5f} +- {s:.5f}", flush=True)
if job == "sign":
    for k in (2, 4, 8, 16, 32, 64, 128):
        m, s = c1_hat(2, 2, k, 1.0, samples=4_000_000 if k <= 32 else 1_000_000, batch=50000, seed=k)
        print(f"c1 V=P=2 kappa=1 k={k}: {m:+.6f} +- {s:.6f}  (k-1)c1={m * (k - 1):+.5f} +- {s * (k - 1):.5f}", flush=True)
