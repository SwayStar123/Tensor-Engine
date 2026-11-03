"""Accumulated change over a run, per layer group, and how coherently steps add up (validation).

Trains the GPT (engine rules, one global base lr) and measures, per module:
* the output change caused by its own parameters' total change W_T - W_0, on a fixed batch at the
  initial inputs, relative to its initial output RMS;
* step coherence: ||W_T - W_0|| / sqrt(sum_t ||dW_t||^2): 1 if steps add like a random walk,
  sqrt(T) if every step points the same way.

Hypothesis: the per-group lr constants that train best equalise the *accumulated* relative change
(not the per-step one, `relative_update.py`), and the difference comes from step coherence.

    python -m experiments.accumulated_update --width 128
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

MODULES = (nn.Linear, nn.Embedding, nn.LayerNorm)


def own_output(m: nn.Module, x: torch.Tensor, params: dict[str, torch.Tensor]) -> torch.Tensor:
    if isinstance(m, nn.Embedding):
        return F.embedding(x, params["weight"])
    if isinstance(m, nn.Linear):
        return F.linear(x, params["weight"], params.get("bias"))
    return F.layer_norm(x, m.normalized_shape, params["weight"], params.get("bias"))


def run(width: int, log2_lr: float, steps: int, seed: int = 0):
    task = gpt_task(steps)
    traced = trace(task.build, task.example, (64, 128), task.layouts)
    rules = parameterize(derive(traced.graph), ADAM)
    torch.manual_seed(seed)
    model = task.build(width).cuda()
    traced.init_(model, rules, {"width": width})
    opt = torch.optim.Adam(traced.param_groups(model, rules, {"width": width}, 2 ** log2_lr, base_eps=1e-12,
                                               base_betas=(0.9, 0.99)), betas=(0.9, 0.99))
    mods = {n: m for n, m in model.named_modules() if isinstance(m, MODULES)}
    init = {n: {p: getattr(m, p).detach().clone() for p in ("weight", "bias") if getattr(m, p, None) is not None}
            for n, m in mods.items()}
    step_sq = {n: 0.0 for n in mods}
    probe = task.batch(np.random.default_rng(999), True)[0]
    io = {}
    hooks = [m.register_forward_hook(lambda m, i, o, n=n: io.__setitem__(n, i[0].detach())) for n, m in mods.items()]
    with torch.no_grad():
        model(*probe)
    for h in hooks:
        h.remove()
    inputs0 = dict(io)
    rng = np.random.default_rng(seed)
    warmup = max(1, steps // 20)
    base = [g["lr"] for g in opt.param_groups]
    for step in range(steps):
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * min(1.0, (step + 1) / warmup)
        before = {n: {p: getattr(m, p).detach().clone() for p in init[n]} for n, m in mods.items()}
        inputs, target = task.batch(rng, False)
        loss = task.loss(model(*inputs), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        for n, m in mods.items():
            step_sq[n] += sum((getattr(m, p).detach() - before[n][p]).pow(2).sum().item() for p in init[n])
    out = {}
    with torch.no_grad():
        for n, m in mods.items():
            final = {p: getattr(m, p).detach() for p in init[n]}
            y0 = own_output(m, inputs0[n], init[n])
            y1 = own_output(m, inputs0[n], final)
            rel = ((y1 - y0).pow(2).mean().sqrt() / y0.pow(2).mean().sqrt()).item()
            total = math.sqrt(sum((final[p] - init[n][p]).pow(2).sum().item() for p in init[n]))
            coherence = total / math.sqrt(step_sq[n]) if step_sq[n] > 0 else float("nan")
            out.setdefault(group_of(n + ".weight", m.weight), []).append((rel, coherence))
    return out, loss.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--log2-lr", type=float, default=-6)
    ap.add_argument("--steps", type=int, default=488)
    args = ap.parse_args()
    out, loss = run(args.width, args.log2_lr, args.steps)
    gm = {g: float(np.exp(np.mean(np.log([r for r, _ in v])))) for g, v in out.items()}
    print(f"width {args.width}, lr 2^{args.log2_lr:g}, {args.steps} steps (train loss {loss:.3f}); "
          f"step coherence: 1 random walk, {math.sqrt(args.steps):.0f} fully coherent")
    for g, v in out.items():
        coh = float(np.mean([c for _, c in v]))
        print(f"  {g:7s} accumulated relative change {gm[g]:7.3f}   step coherence {coh:6.2f}   "
              f"equalising multiplier vs hidden: 2^{math.log2(gm['hidden'] / gm[g]):+.2f}")


if __name__ == "__main__":
    main()
