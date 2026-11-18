"""Is a run reproducible, and how far does a negligible perturbation move it? Engine arm GDN 128 2^-8.5 seed 0: rerun
as logged, and rerun with every ε scaled by (1 + 1e-6)."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from sweep import train  # noqa: E402
from variants import build  # noqa: E402


def nudged(variant, arch, width, seed, lr):
    model, groups = build(variant, arch, width, seed, lr)
    return model, [{**g, "eps": g["eps"] * (1 + 1e-6)} for g in groups]


if __name__ == "__main__":
    torch.set_num_threads(1)
    which = sys.argv[1]
    r = train("engine", "gdn", 128, 2.0 ** -8.5, 0, builder=build if which == "rerun" else nudged)
    print(which, repr(r["excess"]), "logged 0.222581 (eps variant 0.219950)")
