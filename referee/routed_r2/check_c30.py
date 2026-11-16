"""c(F) of eq. (30) (c30.py, finite F) against F c1: slope, O(1) remainder, and the sign at A = V = P = 2, kappa = 1."""
import torch
from c30 import c_hat

torch.set_num_threads(1)
for V, P, k, kappa, Fs, n in [(4, 4, 2, 0.5, (1, 4, 16, 64, 256), 1_000_000), (2, 2, 8, 1.0, (4, 16, 64), 1_000_000),
                              (2, 2, 2, 1.0, (16, 64), 2_000_000), (8, 1, 2, 0.5, (16, 64), 1_000_000)]:
    for F in Fs:
        m, s = c_hat(V, P, k, kappa, F, samples=n if F < 256 else n // 4, batch=20000 if F < 64 else 5000, seed=F)
        print(f"c30 V={V} P={P} k={k} kappa={kappa} F={F}: c={m:+.5f} +- {s:.5f}  c/F={m / F:+.6f} +- {s / F:.6f}",
              flush=True)
