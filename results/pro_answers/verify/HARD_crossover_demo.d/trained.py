"""Focus 3: kernel counts along training on the demo's dense Engine arm at CPU shape (float64, AdamW on the engine's
groups, the release schedule), from two fixed probe batches A, B independent of training and of each other.

Per matrix and probe time, with C = X^T X of a batch's inputs and G its batch gradient (rows g_i), U = sign(G):
  in      in-batch sign count: sum_i u_i C_A u_i = tr C_A (1 + (2/pi)(n-1)/P_eff) per row      (P300's observable)
  fresh   the same step acting on the other batch's inputs, C_B                                 (the answer's h_1)
  px      unweighted input count tr C_A tr C_B / (tr(C_A C_B) P_A P_B / ...) = 1 / E[S_pq^2 / <s>^2]
  pg      population-gradient count: tr-normalised sum_i g^A_i C g^B_i / sum_i g^A_i . g^B_i     (the answer's P_G)
  rho2    <G_A, G_B> / (mean |G|^2 - <G_A, G_B>)
  top     top eigen-share of C;  *_c: the same with the batch mean of the inputs removed (C - P xbar xbar^T)
Lag correlation (M2): <G_t^A, G_{t+d}^B> / sqrt(<G_t^A, G_t^B> <G_{t+d}^A, G_{t+d}^B>).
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
parser.add_argument("--steps", type=int, default=256)
parser.add_argument("--log2-lr", type=float, default=-8.0)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--seq", type=int, default=128)
parser.add_argument("--probe-seqs", type=int, default=32)
parser.add_argument("--law", default="real")
parser.add_argument("--probes", default="0,2,8,9,12,24,32,33,36,48,128,129,132,144,256")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)

cfg = rc.cfg_for(args.width, args.log2_lr, args.seed, args.batch, args.steps, args.seq)
model, groups, info = rc.build(cfg)
model = model.double()
linears = {name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)}
optimizer = torch.optim.AdamW(groups)
initial = [group["lr"] for group in optimizer.param_groups]
probe_rng = np.random.default_rng(77_000 + args.seed)
probe_batches = [rc.windows(probe_rng, args.probe_seqs, args.seq, law=args.law) for _ in range(2)]
train_rng = np.random.default_rng(args.seed)


def collect(x, y):
    """(gradients, input second moments, input sums, positions, loss) of one batch, accumulated over chunks."""
    second, total, count = {}, {}, x.numel()
    def hook(name):
        def forward(mod, inputs, out):
            v = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            second[name] = second.get(name, 0) + v.T @ v
            total[name] = total.get(name, 0) + v.sum(0)
        return forward
    handles = [mod.register_forward_hook(hook(name)) for name, mod in linears.items()]
    model.zero_grad(set_to_none=True)
    loss = 0.0
    for first in range(0, len(x), args.batch):
        part = F.cross_entropy(model(x[first:first + args.batch]).flatten(0, 1), y[first:first + args.batch].flatten(),
                               reduction="sum") / count
        part.backward()
        loss += float(part)
    for handle in handles:
        handle.remove()
    grads = {name: mod.weight.grad.detach().clone() for name, mod in linears.items()}
    model.zero_grad(set_to_none=True)
    return grads, second, total, count, loss


def count_of(quad, level, n):
    excess = quad / level - 1
    return (2 / math.pi) * (n - 1) / excess if excess > 0 else math.inf


def sign_count(G, C):
    """P_eff of the sign step of G acting on inputs with second moment C (row mean; rows with no gradient skipped)."""
    U = torch.sign(G)
    keep = (U != 0).any(1)
    U = U[keep]
    quad = float(((U @ C) * U).sum())
    level = float(((U * U) @ C.diagonal()).sum())
    return count_of(quad, level, G.shape[1])


def centred(C, total, count):
    return C - torch.outer(total, total) / count


def probe():
    (GA, CA, SA, PA, loss), (GB, CB, SB, PB, _) = (collect(*batch) for batch in probe_batches)
    small = collect(probe_batches[0][0][:args.batch], probe_batches[0][1][:args.batch])
    row = {"loss": loss, "matrices": {}}
    for name in linears:
        n = GA[name].shape[1]
        ca, cb = centred(CA[name], SA[name], PA), centred(CB[name], SB[name], PB)
        cross = float((GA[name] * GB[name]).sum())
        energy = 0.5 * float((GA[name] ** 2).sum() + (GB[name] ** 2).sum())
        eig = torch.linalg.eigvalsh(CA[name])
        eig_c = torch.linalg.eigvalsh(ca)
        def px(a, b):
            return float(a.diagonal().sum() * b.diagonal().sum() / (a * b).sum())
        def pg(c):
            chi = float(((GA[name] @ c) * GB[name]).sum()) / (float(c.diagonal().sum()) * cross) if cross > 0 else math.nan
            chi = chi - 1 / n if cross > 0 else math.nan    # isotropic floor of a population gradient with no structure
            return 1 / chi if chi > 0 else math.inf
        row["matrices"][name] = {
            "in": sign_count(GA[name], CA[name]), "in_c": sign_count(GA[name], ca),
            "in_small": sign_count(small[0][name], small[1][name]),
            "in_small_c": sign_count(small[0][name], centred(small[1][name], small[2][name], small[3])),
            "fresh": sign_count(GA[name], CB[name]), "fresh_c": sign_count(GA[name], cb),
            "px": px(CA[name], CB[name]), "px_c": px(ca, cb), "pg": pg(CB[name]), "pg_c": pg(cb),
            "rho2": cross / (energy - cross) if energy > cross else math.inf,
            "top": float(eig[-1] / eig.sum()), "top_c": float(eig_c[-1] / eig_c.sum()),
            "mean_share": 1 - float(eig_c.sum() / eig.sum())}
    return row, GA, GB


probes = sorted(int(p) for p in args.probes.split(",") if int(p) <= args.steps)
result = {"args": vars(args), "probes": {}, "train_loss": [], "grad_dots": {}}
kept = {}
start = time.time()
for step in range(args.steps + 1):
    if step in probes:
        row, GA, GB = probe()
        result["probes"][step] = row
        kept[step] = (GA, GB)
        for lag in (1, 4, 16):
            early = step - lag
            if early in kept:
                (ga, gb), (ha, hb) = kept[early], kept[step]
                result["grad_dots"][f"{early}+{lag}"] = {
                    name: [float((ga[name] * hb[name]).sum()), float((ga[name] * gb[name]).sum()),
                           float((ha[name] * hb[name]).sum())] for name in linears}
        for old in [t for t in kept if t < step - 16]:
            del kept[old]
        shown = {k: row["matrices"][k] for k in ("blocks.0.mixer.wq", "blocks.2.mlp.w1", "out")}
        print(step, f"{time.time() - start:.0f}s loss {row['loss']:.3f}", " | ".join(
            f"{k.split('.')[-1]} in {v['in']:.1f} in_c {v['in_c']:.1f} top {v['top']:.2f} top_c {v['top_c']:.2f}"
            for k, v in shown.items()), flush=True)
        with open(args.out, "w") as handle:
            json.dump(result, handle)
    if step == args.steps:
        break
    scale = _schedule(step, args.steps, cfg.warmup_frac, cfg.final_lr_frac)
    for group, lr in zip(optimizer.param_groups, initial):
        group["lr"] = lr * scale
    optimizer.zero_grad(set_to_none=True)
    x, y = rc.windows(train_rng, args.batch, args.seq, law=args.law)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    optimizer.step()
    result["train_loss"].append(float(loss))
