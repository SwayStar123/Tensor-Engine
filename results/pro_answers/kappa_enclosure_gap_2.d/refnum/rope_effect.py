"""Size of the RoPE fix: kernel means of the rope and ld (reference, NoPE scores) reruns at each layer, against their
Monte Carlo radii r. Usage: python3 .../rope_effect.py."""
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
P = 32
for layer in range(4):
    a, b = (torch.load(os.path.join(HERE, f"state_{m}_l{layer}.pt")) for m in ("ld", "rope"))
    d = (b["att_mean"] - a["att_mean"]).abs()
    se = ((a["att_var"] + b["att_var"]) / a["n"]).sqrt()
    dc = (b["C"] - a["C"]).abs()
    for name, sl in (("SS", (slice(0, P), slice(0, P))), ("HS", (slice(P, 64), slice(0, P)))):
        print(f"l{layer} {name}: max|C_rope - C_ld| = {dc[sl].max():.2e}; max|Att_rope - Att_ld| = {d[sl].max():.2e},"
              f" max |diff|/se = {(d / se.clamp_min(1e-300))[sl].max():.1f}, mean |diff|/se = {(d / se.clamp_min(1e-300))[sl].mean():.2f};"
              f" max r (rope) = {b['r'][sl].max():.2e}")
