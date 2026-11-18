"""Bitwise check: variant "engine" equals the engine arm and "all" the μP arm (init tensors, lr, eps), dense, widths
64 and 256."""
import sys

import torch

from variants import build

sys.path.insert(0, "../transfer_compare")
import arms  # noqa: E402

for width in (64, 256):
    for variant, arm in (("engine", "engine"), ("all", "mup")):
        mv, gv = build(variant, "dense", width, 0, 1.0)
        ma, ga = arms.build(arm, "dense", width, 0, 1.0)
        pa = [p for g in ga for p in g["params"]]
        same = all(torch.equal(a, b) for a, b in zip((p for g in gv for p in g["params"]), pa)) and len(pa) == len(gv)
        coef = all(abs(a["lr"] - b["lr"]) < 1e-15 and abs(a["eps"] - b["eps"]) < 1e-20 for a, b in zip(gv, ga))
        print(f"width {width}: {variant} vs {arm}: tensors equal {same}, lr and eps equal {coef}")
