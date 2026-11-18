"""Per-parameter Adam gradient RMS against the engine's ε, engine arm on the hybrids, at init and after 250 steps at
base lr 2^-8.5, widths 64 / 128 / 256 / 512: whether ε can act, and the measured width exponent of each gradient beside
the exponent of its ε rule."""
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer_compare"))

from arms import BATCH, BETAS  # noqa: E402
from source import Source  # noqa: E402
from sweep import loss_fn  # noqa: E402
from variants import build  # noqa: E402

WIDTHS, STEPS, LR = (64, 128, 256, 512), 250, 2.0 ** -8.5


def grad_rms(arch, width, steps):
    """{role: (mean grad RMS over 4 batches, ε)} after `steps` Adam steps (seed 0)."""
    src, rng = Source(), np.random.default_rng(0)
    net, groups = build("engine", arch, width, 0, LR)
    opt = torch.optim.Adam(groups, betas=BETAS)
    for _ in range(steps):
        opt.zero_grad()
        loss_fn(net, src.sample(BATCH, rng)).backward()
        opt.step()
    eps = {id(p): g["eps"] for g in groups for p in g["params"]}
    acc = {}
    for _ in range(4):
        net.zero_grad()
        loss_fn(net, src.sample(BATCH, rng)).backward()
        for name, p in net.named_parameters():
            role = re.sub(r"blocks\.[0-2]\.", "delta.", re.sub(r"blocks\.3\.", "attn.", name))
            acc.setdefault(role, []).append((p.grad.pow(2).mean().sqrt().item(), eps[id(p)]))
    return {r: (np.mean([g for g, _ in v]), v[0][1]) for r, v in acc.items()}


if __name__ == "__main__":
    torch.set_num_threads(4)
    for arch in ("gdn", "kda"):
        for steps in (0, STEPS):
            data = {w: grad_rms(arch, w, steps) for w in WIDTHS}
            print(f"## {arch}, after {steps} steps: grad RMS at widths {WIDTHS}; min grad/ε; width exponent of "
                  f"grad (fit) and of ε")
            for role in data[64]:
                g = np.array([data[w][role][0] for w in WIDTHS])
                e = np.array([data[w][role][1] for w in WIDTHS])
                fit = np.polyfit(np.log(WIDTHS), np.log(g), 1)[0]
                print(f"{role:28s} " + " ".join(f"{x:.2e}" for x in g) + f"  min g/ε {np.min(g / e):.1e}  "
                      f"exp grad {fit:+.2f}  ε {math.log(e[-1] / e[0]) / math.log(8):+.2f}")
