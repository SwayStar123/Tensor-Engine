"""F200-V08: break-even and divergence-edge lr of the quickstart MLP under sign / Adam steps (see PREREG.md).

PYTHONPATH=. python fleet/V08/run.py OUT.json
"""
import json
import math
import sys
import warnings
from multiprocessing import Pool

import torch
from torch import nn

WIDTHS, SEEDS, D, OUT, BASE = (64, 128, 256, 512, 1024), (0, 1, 2), 8, 2, 64
GRID = [k / 4 for k in range(-64, 25)]
NAMES = ("fc1", "fc2", "head")


def exponents():
    """Width exponents (init std, lr, eps) per parameter, read from the engine's Adam derivation."""
    from tensor_engine import ADAM, MSE, derive_for, parameterize, trace

    class MLP(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.fc1 = nn.Linear(D, width, bias=False)
            self.fc2 = nn.Linear(width, width, bias=False)
            self.head = nn.Linear(width, OUT, bias=False)

        def forward(self, x):
            return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))

    x = torch.randn(32, D)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # CoreUnavailableWarning, stated in PREREG.md
        traced = trace(MLP, lambda m: (x,), widths=(4, 8), layouts={"x": "BF"}, objective=MSE)
        rules = parameterize(derive_for(traced.graph, ADAM), ADAM)
    (axis,) = rules["fc2.weight"].lr.axes
    return {name: tuple(float(getattr(rules[f"{name}.weight"], field).get(axis)) for field in ("init_std", "lr", "eps"))
            for name in NAMES}


def data(control, seed):
    g = torch.Generator().manual_seed(1000 + seed)
    x = math.sqrt(D) * torch.eye(D, dtype=torch.float64) if control else torch.randn(32, D, generator=g, dtype=torch.float64)
    return x, torch.randn(x.shape[0], OUT, generator=g, dtype=torch.float64)


def init(n, seed, exps):
    g = torch.Generator().manual_seed(seed)
    shapes = {"fc1": (n, D), "fc2": (n, n), "head": (OUT, n)}
    fans = {"fc1": D, "fc2": BASE, "head": BASE}  # std 1/sqrt(fan_in) at the base width, moved by the engine's exponent
    return [torch.randn(shapes[k], generator=g, dtype=torch.float64) * fans[k] ** -0.5 * (n / BASE) ** exps[k][0]
            for k in NAMES]


def grads(ws, x, y):
    a1 = torch.tanh(x @ ws[0].T)
    a2 = torch.tanh(a1 @ ws[1].T)
    r = a2 @ ws[2].T - y
    df = 2 * r / r.numel()
    dh2 = (df @ ws[2]) * (1 - a2 * a2)
    dh1 = (dh2 @ ws[1]) * (1 - a1 * a1)
    return r.square().mean().item(), [dh1.T @ x, dh2.T @ a1, df.T @ a2], (a1, a2)


def action(ws, x, steps, acts):
    """Mean square of the output's forward derivative along ``steps``."""
    a1, a2 = acts
    da1 = (1 - a1 * a1) * (x @ steps[0].T)
    da2 = (1 - a2 * a2) * (da1 @ ws[1].T + a1 @ steps[1].T)
    return (da2 @ ws[2].T + a2 @ steps[2].T).square().mean().item()


def train(ws, x, y, lrs, eps, c, horizon, adam):
    ws = [w.clone() for w in ws]
    m = [torch.zeros_like(w) for w in ws]
    v = [torch.zeros_like(w) for w in ws]
    for t in range(1, horizon + 1):
        loss, gs, _ = grads(ws, x, y)
        if not math.isfinite(loss):
            return math.inf
        for i, g in enumerate(gs):
            if adam:
                m[i].mul_(0.9).add_(g, alpha=0.1)
                v[i].mul_(0.999).addcmul_(g, g, value=0.001)
                step = (m[i] / (1 - 0.9 ** t)) / ((v[i] / (1 - 0.999 ** t)).sqrt() + eps[i])
            else:
                step = g.sign()
            ws[i].add_(step, alpha=-c * lrs[i])
    loss = grads(ws, x, y)[0]
    return loss if math.isfinite(loss) else math.inf


def crossing(f, level, lo, hi):
    """log2 c in [lo, hi] where f crosses ``level`` upward (f(lo) < level <= f(hi)), by 8 bisections."""
    for _ in range(8):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < level else (lo, mid)
    return (lo + hi) / 2


def cell(args):
    control, seed, n, exps = args
    torch.set_num_threads(1)
    x, y = data(control, seed)
    ws = init(n, seed, exps)
    lrs = [(n / BASE) ** exps[k][1] for k in NAMES]
    eps = [1e-12 * (n / BASE) ** exps[k][2] for k in NAMES]
    loss0, gs, acts = grads(ws, x, y)
    steps = [-lr * g.sign() for lr, g in zip(lrs, gs)]
    zero = [torch.zeros_like(w) for w in ws]
    out = {"control": control, "seed": seed, "n": n, "loss0": loss0,
           "first_order": sum((lr * g.abs().sum()).item() for lr, g in zip(lrs, gs)),
           "action": {"joint": action(ws, x, steps, acts),
                      **{k: action(ws, x, [s if j == i else z for j, (s, z) in enumerate(zip(steps, zero))], acts)
                         for i, k in enumerate(NAMES)}},
           "runs": {}}
    for name, horizon, adam in (("sign_T1", 1, False), ("sign_T64", 64, False), ("adam_T64", 64, True)):
        cache = {}

        def f(k):
            if k not in cache:
                cache[k] = train(ws, x, y, lrs, eps, 2.0 ** k, horizon, adam)
            return cache[k]

        curve = [f(k) for k in GRID]
        best = min(range(len(GRID)), key=curve.__getitem__)
        run = {"curve": curve, "best": GRID[best], "best_loss": curve[best], "break_even": None, "edge10": None,
               "edge100": None}
        if curve[best] < loss0:
            up = next((i for i in range(best + 1, len(GRID)) if curve[i] >= loss0), None)
            if up is not None:
                run["break_even"] = crossing(f, loss0, GRID[up - 1], GRID[up])
                for key, factor in (("edge10", 10), ("edge100", 100)):
                    hit = next((i for i in range(up, len(GRID)) if curve[i] >= factor * loss0), None)
                    if hit is not None:
                        run[key] = crossing(f, factor * loss0, GRID[hit - 1], GRID[hit])
        out["runs"][name] = run
    return out


if __name__ == "__main__":
    exps = exponents()
    print("engine exponents (init std, lr, eps):", exps, flush=True)
    jobs = [(control, seed, n, exps) for n in reversed(WIDTHS) for control in (False, True) for seed in SEEDS]
    with Pool(4) as pool:
        cells = []
        for done in pool.imap_unordered(cell, jobs):
            cells.append(done)
            print(done["control"], done["seed"], done["n"],
                  {k: (r["break_even"], r["edge10"]) for k, r in done["runs"].items()}, flush=True)
    json.dump({"exponents": exps, "cells": cells}, open(sys.argv[1], "w"))
