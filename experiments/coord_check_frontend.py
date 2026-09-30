"""Coordinate check for real models with frontend-derived rules (validation).

Trains a model for a few Adam steps at several widths with the engine's rules (or standard
PyTorch parameterisation) and reports the RMS change of every leaf module's output on a fixed
batch. Correct rules give changes that are flat in width; a slope means some assumption of the
derivation does not hold for this architecture.

    python -m experiments.coord_check_frontend --arch hdit
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from tensor_engine import Adam, derive, parameterize
from tensor_engine.frontend import trace
from experiments.lr_transfer import TASKS


def changes(task, traced, rules, width, lr, steps, param, seed=0):
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    if param == "engine":
        traced.init_(model, rules, width)
        opt = torch.optim.Adam(traced.param_groups(model, rules, width, lr, base_eps=1e-12), betas=(0.9, 0.99))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.99), eps=1e-12)
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach()))
             for name, m in model.named_modules() if len(list(m.children())) == 0 and name]
    probe, _ = task.batch(np.random.default_rng(7), True)
    with torch.no_grad():
        model(*probe)
    before = dict(outputs)
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        model(*probe)
    for h in hooks:
        h.remove()
    return {k: (outputs[k] - before[k]).pow(2).mean().sqrt().item() for k in before}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="hdit")
    ap.add_argument("--widths", default="32,64,128,256")
    ap.add_argument("--lr", type=float, default=2 ** -8)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--param", default="engine")
    args = ap.parse_args()
    task = TASKS[args.arch](args.steps)
    widths = [int(w) for w in args.widths.split(",")]
    traced = trace(task.build, task.example, (widths[0], 2 * widths[0]), task.layouts)
    rules = parameterize(derive(traced.graph), Adam())
    rows = {w: changes(task, traced, rules, w, args.lr, args.steps, args.param) for w in widths}
    names = list(rows[widths[0]])
    print(f"{args.param} rules, {args.arch}, lr {args.lr:g}, {args.steps} steps: slope of log RMS change vs log width")
    slopes = []
    for k in names:
        a, b = rows[widths[0]][k], rows[widths[-1]][k]
        if a > 0 and b > 0:
            slope = math.log(b / a) / math.log(widths[-1] / widths[0])
            slopes.append(slope)
            print(f"  {k:32s} " + "  ".join(f"{rows[w][k]:.3e}" for w in widths) + f"   slope {slope:+.2f}")
    print(f"median slope {np.median(slopes):+.2f}")


if __name__ == "__main__":
    main()
