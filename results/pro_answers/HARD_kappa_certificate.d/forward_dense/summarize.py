"""Summaries of `width_scan.py` runs: means with standard errors (antithetic pairs averaged first) and n * mean."""
import glob
import re

import torch

import chain as C

names = ["a_out (particles)", "b_out * K", "a_out (kernel, exact given K~)", "a_norm", "b0_norm * K",
         "mean K~_HS", "mean K~_HS^2"]
for path in sorted(glob.glob("runs/scan_w*.pt"), key=lambda p: int(re.search(r"w(\d+)", p).group(1))):
    w = int(re.search(r"w(\d+)", path).group(1))
    n = C.BASE * w
    raw = torch.load(path)
    print(f"w = {w}  n = {n}  replicas = {len(raw)}")
    print(f"   per-replica sd (one init, no antithetic twin): a_out {raw[:, 0, 0].std():.3e}, b_out * K "
          f"{raw[:, 0, 1].std() * C.K_CLASSES:.3e}, a_norm {raw[:, 0, 3].std():.3e}, b0_norm * K "
          f"{raw[:, 0, 4].std() * C.K_CLASSES:.3e}")
    x = raw.mean(1)        # antithetic pairs
    x[:, 1] *= C.K_CLASSES
    x[:, 4] *= C.K_CLASSES
    for i, name in enumerate(names):
        mean, se = x[:, i].mean().item(), (x[:, i].std() / len(x) ** 0.5).item()
        print(f"   {name:32s} mean {mean:+.4e} +- {se:.1e}   n*mean {n * mean:+.4f} +- {n * se:.4f}")
