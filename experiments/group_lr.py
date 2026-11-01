"""Do per-layer-group learning-rate *constants* matter on top of the engine's exponents? (validation)

The engine fixes how each group's lr scales (exponents); the O(1) constant in front is today the
same global base lr for every group (relative to the base model's PyTorch init). Here each group's
lr is multiplied by 2^k around the best global lr, one group at a time. If every group's optimum
sits near x1, constants barely matter for lr-free training; if not, the engine needs them.

Groups: embeddings, hidden matrices, vectors (norm gains, biases), output head.

    python -m experiments.group_lr --width 128
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import torch

from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from experiments.lr_transfer import fit_optimum, gpt_task


def group_of(name: str, p: torch.Tensor) -> str:
    if name.startswith(("wte", "wpe")):
        return "embed"
    if name.startswith("lm_head"):
        return "head"
    return "hidden" if p.dim() == 2 else "vector"


def train(task, traced, rules, width, lr, seed, multipliers):
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    traced.init_(model, rules, {"width": width})
    groups = traced.param_groups(model, rules, {"width": width}, lr, base_eps=1e-12, base_betas=(0.9, 0.99))
    params = dict(model.named_parameters())
    for g in groups:
        g["lr"] *= multipliers.get(group_of(g["name"], params[g["name"]]), 1.0)
    opt = torch.optim.Adam(groups, betas=(0.9, 0.99))
    rng = np.random.default_rng(seed)
    warmup = max(1, task.steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(task.steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        if not torch.isfinite(loss):
            return float("nan")
        opt.zero_grad()
        loss.backward()
        opt.step()
    eval_rng = np.random.default_rng(123)
    with torch.no_grad():
        return float(np.mean([task.loss(model(*i), t).item() for i, t in (task.batch(eval_rng, True) for _ in range(8))]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--log2-lr", type=float, default=-6)
    ap.add_argument("--log2-mults", default="-4,-2,0,2,4")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--steps", type=int, default=488)
    args = ap.parse_args()
    task = gpt_task(args.steps)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    rules = parameterize(derive(traced.graph), ADAM)
    ks = [float(k) for k in args.log2_mults.split(",")]
    base = [train(task, traced, rules, args.width, 2 ** args.log2_lr, s, {}) for s in range(args.seeds)]
    print(f"width {args.width}, base lr 2^{args.log2_lr:g}: loss at x1 = {np.median(base):.4f}")
    print("group    " + "  ".join(f"x2^{k:<4g}" for k in ks) + "   best multiplier (fit)")
    for group in ("embed", "hidden", "vector", "head"):
        losses = np.array([[b if k == 0 else train(task, traced, rules, args.width, 2 ** args.log2_lr, s, {group: 2 ** k})
                            for s, b in zip(range(args.seeds), base)] for k in ks])
        fits = [fit_optimum(ks, losses[:, s]) for s in range(args.seeds)]
        fit = "edge" if any(f is None for f in fits) else f"2^{np.median(fits):+.2f}"
        print(f"{group:8s} " + "  ".join(f"{np.median(r):7.4f}" for r in losses) + f"   {fit}", flush=True)


if __name__ == "__main__":
    main()
