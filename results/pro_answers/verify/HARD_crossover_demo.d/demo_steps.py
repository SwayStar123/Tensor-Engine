"""O9 for the first steps: the demo's dense Engine arm at its own shape (width 256, 256 x 1024 real-text positions per
step, the 512-step schedule, AdamW on the engine's groups), truncated after --steps steps. fp32 on CPU (the demo: bf16
autocast, fp32 master weights); kernels accumulated in float64 over chunks.

Per step, from the training batch itself, per matrix: the sign count of the batch gradient (`in`), the count of the
executed Adam update W_after - W_before on the same inputs (`executed`: memory included), both also with the batch
mean of the inputs removed (`*_c`), and the top eigen-share of the input second moment (`top`, `top_c`).
"""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import refcommon as rc
from experiments.release.train import _schedule

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=256)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--steps", type=int, default=12)
parser.add_argument("--total-steps", type=int, default=512)
parser.add_argument("--log2-lr", type=float, default=-8.0)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--seq", type=int, default=1024)
parser.add_argument("--chunk", type=int, default=4)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)

cfg = rc.cfg_for(args.width, args.log2_lr, args.seed, args.batch, args.total_steps, args.seq)
model, groups, info = rc.build(cfg)
linears = {name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)}
optimizer = torch.optim.AdamW(groups)
initial = [group["lr"] for group in optimizer.param_groups]
rng = np.random.default_rng(args.seed)
positions = args.batch * args.seq
second, total = {}, {}


def hook(name):
    def forward(mod, inputs, out):
        v = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).double()
        second[name] = second.get(name, 0) + v.T @ v
        total[name] = total.get(name, 0) + v.sum(0)
    return forward


for name, mod in linears.items():
    mod.register_forward_hook(hook(name))


def count(U, C):
    keep = (U != 0).any(1)
    U = U[keep]
    excess = float(((U @ C) * U).sum()) / float(((U * U) @ C.diagonal()).sum()) - 1
    return (2 / math.pi) * (U.shape[1] - 1) / excess if excess > 0 else math.inf


result = {"args": vars(args), "steps": []}
start = time.time()
for step in range(args.steps):
    scale = _schedule(step, args.total_steps, cfg.warmup_frac, cfg.final_lr_frac)
    for group, lr in zip(optimizer.param_groups, initial):
        group["lr"] = lr * scale
    optimizer.zero_grad(set_to_none=True)
    second.clear()
    total.clear()
    loss = 0.0
    for first in range(0, args.batch, args.chunk):
        x, y = rc.windows(rng, min(args.chunk, args.batch - first), args.seq)
        part = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum") / positions
        part.backward()
        loss += float(part)
    before = {name: mod.weight.detach().clone() for name, mod in linears.items()}
    optimizer.step()
    row = {"step": step, "loss": loss, "lr_scale": scale, "matrices": {}}
    for name, mod in linears.items():
        G = mod.weight.grad.detach().double()
        delta = (mod.weight.detach() - before[name]).double()
        C = second[name]
        Cc = C - torch.outer(total[name], total[name]) / positions
        eig, eig_c = torch.linalg.eigvalsh(C), torch.linalg.eigvalsh(Cc)
        row["matrices"][name] = {
            "in": count(torch.sign(G), C), "in_c": count(torch.sign(G), Cc),
            "executed": count(delta, C), "executed_c": count(delta, Cc),
            "top": float(eig[-1] / eig.sum()), "top_c": float(eig_c[-1] / eig_c.sum()),
            "mean_share": 1 - float(eig_c.sum() / eig.sum()),
            "eps_saturation": float((G.abs() / (G.abs() + 1e-8)).mean())}
    result["steps"].append(row)
    shown = {k: row["matrices"][k] for k in ("blocks.0.mlp.w1", "blocks.2.mlp.w1", "out")}
    print(step, f"{time.time() - start:.0f}s loss {loss:.4f}", " | ".join(
        f"{k} in {v['in']:.1f} exec {v['executed']:.1f} in_c {v['in_c']:.1f} top {v['top']:.2f}" for k, v in shown.items()),
        flush=True)
    with open(args.out, "w") as handle:
        json.dump(result, handle)
