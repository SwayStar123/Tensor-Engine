"""Relative output change per step of each layer group at init (predicts per-group lr constants).

For Adam's first step (a sign update) with the engine's per-parameter lr at base lr 1, measures
for every module the RMS change of its output caused by its own parameters' update, relative to
the RMS of its output. If the right constants give every layer the same relative change, each
group's optimal lr multiplier is ~ 1 / (its relative change), normalised to the hidden matrices.
Compare with `group_lr.py`.

    python -m experiments.relative_update --width 128
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from experiments.group_lr import group_of
from experiments.lr_transfer import gpt_task


def relative_changes(width: int, seed: int = 0) -> dict[str, list[float]]:
    task = gpt_task(1)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    rules = parameterize(derive(traced.graph), ADAM)
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    traced.init_(model, rules, {"width": width})
    lrs = {g["name"]: g["lr"] for g in traced.param_groups(model, rules, {"width": width}, 1.0, base_eps=1e-12,
                                                           base_betas=(0.9, 0.99))}
    io = {}
    hooks = [m.register_forward_hook(lambda m, i, o, name=name: io.__setitem__(name, (i[0].detach(), o.detach())))
             for name, m in model.named_modules() if isinstance(m, (nn.Linear, nn.Embedding, nn.LayerNorm))]
    inputs, target = task.batch(np.random.default_rng(seed), False)
    task.loss(model(*inputs), target).backward()
    for h in hooks:
        h.remove()
    out = {}
    for name, m in model.named_modules():
        if name not in io:
            continue
        x, y = io[name]
        step = {p: -lrs[f"{name}.{p}"] * torch.sign(getattr(m, p).grad) for p in ("weight", "bias")
                if getattr(m, p, None) is not None}
        if isinstance(m, nn.Embedding):
            dy = F.embedding(x, step["weight"])
        elif isinstance(m, nn.Linear):
            dy = F.linear(x, step["weight"], step.get("bias"))
        else:
            xhat = F.layer_norm(x, m.normalized_shape)
            dy = xhat * step["weight"] + step.get("bias", 0)
        rel = (dy.pow(2).mean().sqrt() / y.pow(2).mean().sqrt()).item()
        group = group_of(name + ".weight", m.weight)
        out.setdefault(group, []).append(rel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    args = ap.parse_args()
    rel = {g: float(np.exp(np.mean(np.log(v)))) for g, v in relative_changes(args.width).items()}
    print(f"width {args.width}: relative output change per step at base lr 1 (geometric mean per group)")
    for g, r in rel.items():
        print(f"  {g:7s} {r:9.3f}   predicted best multiplier vs hidden: 2^{math.log2(rel['hidden'] / r):+.2f}")


if __name__ == "__main__":
    main()
