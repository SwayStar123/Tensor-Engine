"""Coordinate check for the disputed Muon cells (conv1d w/b, dt_proj.bias, A_log, D): engine lr n^0 vs blind n^(1/2).

Init and lr exponents of every other tensor follow the engine's Muon table (identical to the blind's), set by hand:
setup refused the target (`check_forward`), so this re-implements the table, it is not `EngineOptimizer`.
Modes for the disputed tensors: adam0 (the engine's execution: Muon runs Adam on vectors, lr n^0),
muon0 / muonh (literal Newton-Schulz Muon on the tensor reshaped to rows x rest, lr n^0 / n^(1/2))."""
import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mamba import LM  # noqa: E402

BASE, STEPS = 64, 10
DISPUTED = ("mamba.conv1d.weight", "mamba.conv1d.bias", "mamba.dt_proj.bias", "mamba.A_log", "mamba.D")
HIDDEN = ("mamba.in_proj.weight", "mamba.x_dt.weight", "mamba.dt_proj.weight", "mamba.out_proj.weight")
OUTPUT = ("mamba.x_B.weight", "mamba.x_C.weight", "head.weight")


def ns(g, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-7)
    tall = x.shape[0] > x.shape[1]
    x = x.T if tall else x
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return x.T if tall else x


def run(width, seed, mode):
    torch.manual_seed(seed)
    m = LM(width)
    r = width / BASE
    with torch.no_grad():
        for n in HIDDEN:
            p = m.get_parameter(n)
            p.normal_(0, p.shape[1] ** -0.5)
        for n in OUTPUT:
            p = m.get_parameter(n)
            p.normal_(0, 1 / p.shape[1])
        m.embed.weight.normal_(0, 1)
    p0 = {n: p.detach().clone() for n, p in m.named_parameters()}
    adam_names = ["embed.weight", "norm1.weight", "norm2.weight"] + (list(DISPUTED) if mode == "adam0" else [])
    adam = torch.optim.Adam([m.get_parameter(n) for n in adam_names], lr=1e-2)
    muon_lr = {n: 0.02 for n in HIDDEN} | {n: 0.02 * r ** -0.5 for n in OUTPUT}
    if mode != "adam0":
        muon_lr |= {n: 0.02 * (r ** 0.5 if mode == "muonh" else 1.0) for n in DISPUTED}
    mom = {n: torch.zeros_like(m.get_parameter(n)) for n in muon_lr}
    g = torch.Generator().manual_seed(1000 + seed)
    ids = torch.randint(0, 32, (8, 9), generator=g)
    probe = {}
    m.mamba.register_forward_hook(lambda mod, i, o: probe.__setitem__("y", o.detach()))
    m(ids[:, :-1])
    y0 = probe["y"]
    for _ in range(STEPS):
        loss = F.cross_entropy(m(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        m.zero_grad()
        loss.backward()
        adam.step()
        with torch.no_grad():
            for n, lr in muon_lr.items():
                p = m.get_parameter(n)
                mom[n].mul_(0.95).add_(p.grad)
                u = (p.grad + 0.95 * mom[n]).reshape(p.shape[0], -1)
                p.sub_(lr * ns(u).reshape(p.shape))
    m(ids[:, :-1])
    out = {n: (m.get_parameter(n).detach() - p0[n]).pow(2).mean().sqrt().item() for n in DISPUTED}
    out["dy_block"] = (probe["y"] - y0).pow(2).mean().sqrt().item()
    out["loss"] = loss.item()
    return out


if __name__ == "__main__":
    torch.set_num_threads(4)
    widths, res = (64, 128, 256, 512), {}
    for mode in ("adam0", "muon0", "muonh"):
        for w in widths:
            res[f"{mode}/{w}"] = [run(w, s, mode) for s in range(3)]
    keys = list(DISPUTED) + ["dy_block", "loss"]
    print("mode   key                 " + "  ".join(f"w{w:<8}" for w in widths) + "  slope(log2)")
    for mode in ("adam0", "muon0", "muonh"):
        for k in keys:
            means = [sum(x[k] for x in res[f"{mode}/{w}"]) / 3 for w in widths]
            slope = (math.log(means[-1]) - math.log(means[0])) / math.log(widths[-1] / widths[0]) if k != "loss" else float("nan")
            print(f"{mode:6} {k:20}" + "  ".join(f"{v:<9.3g}" for v in means) + f"  {slope:+.2f}")
    json.dump(res, open(__file__.rsplit("/", 1)[0] + "/coord_results.json", "w"), indent=1)
