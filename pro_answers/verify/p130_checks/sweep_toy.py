"""Numerical toy for the demo consequence: Adam lr sweeps (float64) on the demo Llama (width 64, depth 2, head dim 16,
bigram data) for GDN, the restricted KDA at GDN's tied init, full KDA from that tied init, and full KDA at its native init.
Usage: python sweep_toy.py VARIANT  (writes sweep_VARIANT.json); python sweep_toy.py report."""
import json
import math
import sys

import numpy as np
import torch

from common import batches, loss, model, restrict, tie

LRS = [2.0 ** e for e in range(-11, -3)]
SEEDS, STEPS, SEQ = (0, 1, 2), 300, 32
VARIANTS = ("gdn", "restricted", "kda_tied", "kda_native")


def build(variant, seed):
    if variant == "gdn":
        return model("gdn", seed, torch.float64, seq=SEQ)
    if variant == "kda_native":
        return model("kda", seed, torch.float64, seq=SEQ)
    m = tie(model("gdn", seed, torch.float64, seq=SEQ), model("kda", seed, torch.float64, seq=SEQ))
    return restrict(m) if variant == "restricted" else m


def train(variant, seed, lr):
    m = build(variant, seed)
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    for x in batches(100 + seed, STEPS, seq=SEQ):
        opt.zero_grad()
        loss(m, x).backward()
        opt.step()
    with torch.no_grad():
        return float(np.mean([loss(m, x).item() for x in batches(999, 8, seq=SEQ)]))   # held-out: same chain, new draws


def vertex(lrs, ys):
    """Parabola vertex in log2 lr through the best point and its neighbours (an edge best is returned as is)."""
    i = int(np.argmin(ys))
    if i in (0, len(ys) - 1):
        return math.log2(lrs[i])
    x = np.log2(lrs[i - 1:i + 2])
    a, b, _ = np.polyfit(x, ys[i - 1:i + 2], 2)
    return -b / (2 * a)


def report():
    res = {v: json.load(open(f"sweep_{v}.json")) for v in VARIANTS}
    print("held-out loss, mean over seeds (sd), per log2 lr", [int(math.log2(lr)) for lr in LRS])
    for v in VARIANTS:
        a = np.array(res[v])
        print(f"  {v:11s}", " ".join(f"{m:.4f}({s:.4f})" for m, s in zip(a.mean(0), a.std(0))))
    for v in VARIANTS:
        a = np.array(res[v])
        per = [vertex(LRS, row) for row in a]
        print(f"  {v:11s} optimum log2 lr: mean-curve {vertex(LRS, a.mean(0)):+.3f}; per seed "
              f"{[round(float(x), 3) for x in per]}; shift vs GDN (paired) "
              f"{np.mean(np.array(per) - np.array([vertex(LRS, r) for r in np.array(res['gdn'])])):+.3f} octaves")
    g = np.array(res["gdn"])
    for v in VARIANTS[1:]:
        print(f"  max |{v} - gdn| held-out loss over the grid: {np.abs(np.array(res[v]) - g).max():.2e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "report":
        report()
    else:
        v = sys.argv[1]
        out = [[train(v, s, lr) for lr in LRS] for s in SEEDS]
        json.dump(out, open(f"sweep_{v}.json", "w"))
