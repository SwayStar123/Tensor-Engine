"""Quadratic-model optimal step per layer group (a candidate theory for per-group lr constants).

Along each group's Adam/sign direction s (engine per-parameter lr at base 1, the group's other
parameters held), the loss is L(t) ~ L - t g.s + t^2/2 s'Hs, minimised at t* = g.s / s'Hs.
If per-group constants follow curvature, the best multiplier of each group relative to the hidden
matrices is t*_group / t*_hidden. Measured at init and after some training at the global lr, on
several batches (median). Compare with `group_lr.py`.

    python -m experiments.curvature_lr --width 128
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from experiments.group_lr import group_of
from experiments.lr_transfer import gpt_task

GROUPS = ("embed", "hidden", "vector", "head")


def optimal_steps(model, task, lrs, rng) -> dict[str, float]:
    params = dict(model.named_parameters())
    inputs, target = task.batch(rng, False)
    loss = task.loss(model(*inputs), target)
    grads = torch.autograd.grad(loss, list(params.values()), create_graph=True)
    out = {}
    for group in GROUPS:
        names = [n for n in params if group_of(n, params[n]) == group]
        idx = [list(params).index(n) for n in names]
        s = [-lrs[n] * torch.sign(grads[i]).detach() for n, i in zip(names, idx)]
        slope = sum((grads[i] * d).sum() for i, d in zip(idx, s))                   # dL/dt = g.s (< 0)
        hs = torch.autograd.grad(slope, [params[n] for n in names], retain_graph=True)
        curvature = sum((h * d).sum() for h, d in zip(hs, s)).item()                 # s'Hs
        out[group] = -slope.item() / curvature if curvature > 0 else float("inf")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--log2-lr", type=float, default=-6)
    ap.add_argument("--train-steps", default="0,50,200")
    args = ap.parse_args()
    task = gpt_task(488)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    rules = parameterize(derive(traced.graph), ADAM)
    torch.manual_seed(0)
    model = task.build(args.width).cuda()
    traced.init_(model, rules, {"width": args.width})
    lrs = {g["name"]: g["lr"] for g in traced.param_groups(model, rules, {"width": args.width}, 1.0, base_eps=1e-12,
                                                           base_betas=(0.9, 0.99))}
    opt = torch.optim.Adam(traced.param_groups(model, rules, {"width": args.width}, 2 ** args.log2_lr, base_eps=1e-12,
                                               base_betas=(0.9, 0.99)),
                           betas=(0.9, 0.99))
    rng = np.random.default_rng(0)
    done = 0
    print("quadratic-model optimal base lr per group (median over 8 batches), and multiplier vs hidden")
    for target_steps in (int(s) for s in args.train_steps.split(",")):
        while done < target_steps:
            inputs, target = task.batch(rng, False)
            loss = task.loss(model(*inputs), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            done += 1
        with sdpa_kernel(SDPBackend.MATH):    # the fused kernels have no double backward
            probe = [optimal_steps(model, task, lrs, np.random.default_rng(100 + k)) for k in range(8)]
        t = {g: float(np.median([p[g] for p in probe])) for g in GROUPS}
        print(f"after {done:3d} steps: " + "   ".join(
            f"{g} 2^{math.log2(t[g]):+.2f} (x2^{math.log2(t[g] / t['hidden']):+.2f})" for g in GROUPS), flush=True)


if __name__ == "__main__":
    main()
