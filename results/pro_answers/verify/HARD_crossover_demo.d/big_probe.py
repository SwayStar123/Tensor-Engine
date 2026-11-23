"""The trained counts at the demo's batch in positions: the CPU-shape run of trained.py (same seed, schedule and data
order) stopped at --at, then one probe batch of --probe-seqs x 128 real-text positions (2048 x 128 = the demo's
262,144), float64. Per matrix: the in-batch sign count of that batch's gradient, with and without the inputs' batch
mean, and the top eigen-share of the inputs' second moment."""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import refcommon as rc
from experiments.release.train import _schedule

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--at", type=int, default=128)
parser.add_argument("--steps", type=int, default=256)
parser.add_argument("--probe-seqs", type=int, default=2048)
parser.add_argument("--chunk", type=int, default=32)
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)
BATCH, SEQ = 8, 128

cfg = rc.cfg_for(256, -8.0, args.seed, BATCH, args.steps, SEQ)
model, groups, info = rc.build(cfg)
model = model.double()
linears = {name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)}
optimizer = torch.optim.AdamW(groups)
initial = [group["lr"] for group in optimizer.param_groups]
probe_rng = np.random.default_rng(77_000 + args.seed)
for _ in range(2):
    rc.windows(probe_rng, 32, SEQ)            # trained.py's two probe batches, so the big one is independent of them
train_rng = np.random.default_rng(args.seed)
for step in range(args.at):
    scale = _schedule(step, args.steps, cfg.warmup_frac, cfg.final_lr_frac)
    for group, lr in zip(optimizer.param_groups, initial):
        group["lr"] = lr * scale
    optimizer.zero_grad(set_to_none=True)
    x, y = rc.windows(train_rng, BATCH, SEQ)
    F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    optimizer.step()

second, total = {}, {}


def hook(name):
    def forward(mod, inputs, out):
        v = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        second[name] = second.get(name, 0) + v.T @ v
        total[name] = total.get(name, 0) + v.sum(0)
    return forward


for name, mod in linears.items():
    mod.register_forward_hook(hook(name))
positions = args.probe_seqs * SEQ
model.zero_grad(set_to_none=True)
loss = 0.0
for first in range(0, args.probe_seqs, args.chunk):
    x, y = rc.windows(probe_rng, args.chunk, SEQ)
    part = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum") / positions
    part.backward()
    loss += float(part)


def count(G, C):
    U = torch.sign(G)
    U = U[(U != 0).any(1)]
    excess = float(((U @ C) * U).sum()) / float(((U * U) @ C.diagonal()).sum()) - 1
    return (2 / math.pi) * (G.shape[1] - 1) / excess if excess > 0 else math.inf


result = {"args": vars(args), "loss": loss, "matrices": {}}
for name, mod in linears.items():
    G, C = mod.weight.grad.detach(), second[name]
    Cc = C - torch.outer(total[name], total[name]) / positions
    eig = torch.linalg.eigvalsh(C)
    result["matrices"][name] = {"in": count(G, C), "in_c": count(G, Cc), "top": float(eig[-1] / eig.sum())}
    print(name, "in %.1f in_c %.1f top %.3f" % tuple(result["matrices"][name].values()), flush=True)
json.dump(result, open(args.out, "w"), indent=1)
