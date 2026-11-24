"""Reads `f2_exec.py`'s JSON: per group the four-run weight (steps 1/4, 1/2; c the curvature of the shared curve's
nine-point cubic at its minimum) against the direct shift of the shared optimum per unit planted delta (central
difference at +-delta), seed bootstrap standard errors; controls.

    python f2_exec_an.py out/f2_exec.json
"""
import json
import sys

import numpy as np

from f2_exec import argmin

d = json.load(open(sys.argv[1]))
grid, base = np.array(d["grid"]), np.array(d["base"])
n = len(base)
names = list(d["groups"])
MIX = np.array([1, -1, -1, 1])


def read(pick):
    """{quantity: value} on the seeds ``pick``."""
    s0, c = argmin(grid, base[pick].mean(0))
    out = {"s0": s0, "c": c}
    for step in ("0.25", "0.5"):
        three = np.array(d["centre3"][step])[pick].mean(0)
        out[f"c by the 3-point stencil at {step}"] = (three[0] - 2 * three[1] + three[2]) / float(step) ** 2
        for name in names:
            mixed = np.array(d["groups"][name]["corners"][step])[pick].mean(0) @ MIX / (4 * float(step) ** 2)
            out[f"w {step} {name}"] = mixed / c
        out[f"sum w {step}"] = sum(out[f"w {step} {name}"] for name in names)
    for name in names:
        low, high = (argmin(grid, np.array(d["groups"][name]["planted"][k])[pick].mean(0))[0] for k in ("-1", "1"))
        out[f"direct {name}"] = -(high - low) / (2 * d["delta"])
        out[f"gap {name}"] = out[f"direct {name}"] - out[f"w 0.25 {name}"]
        out[f"gap at 1/2 {name}"] = out[f"direct {name}"] - out[f"w 0.5 {name}"]
    for name, other in zip(names, names[1:] + names[:1]):
        out[f"control: direct {name} - w 0.5 of {other}"] = out[f"direct {name}"] - out[f"w 0.5 {other}"]
    return out


full = read(np.arange(n))
rng = np.random.default_rng(0)
boot = [read(rng.integers(0, n, n)) for _ in range(400)]
print(f"{n} seeds, embedding lr offset {d['offset'][0]:+g} octaves, planted delta +-{d['delta']}, shared optimum "
      f"{d['s0']:+.3f}")
for key, value in full.items():
    se = np.nanstd([b[key] for b in boot])
    print(f"  {key:45s} {value:+.4f} ({se:.4f})" + (f"   z {value / se:+.1f}" if "gap" in key or "control" in key else ""))
