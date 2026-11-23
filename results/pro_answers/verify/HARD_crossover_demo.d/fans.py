"""Step-1 meeting fans of every weight matrix on the demo's dense Engine arm (arms.build), float64, at any batch.

The batch gradient G and the input second moment C = X^T X are accumulated over chunks, so the demo's 256 x 1024
positions fit on CPU. Per matrix (rows i, fan-in n, P positions, tr C = n P <s>):
  rayleigh  1/P_eff = mean_i g_i C g_i^T / (|g_i|^2 tr C), less the sample Gram's 1/n (P300's estimator, T1.1)
  sign      the in-batch action of U = sign(G):  A^2 = sum_i u_i C u_i^T / (m P)  = n<s>(1 + (2/pi)(n-1)/P_eff)
  executed  the same from W_after - W_before of one optimizer step (torch AdamW as release/train.py, or
            EngineOptimizer), weight decay 0, lr 1e-6
Controls: --law uniform (uniform ids and targets), --law shuffled (real ids, targets permuted over the batch).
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

parser = argparse.ArgumentParser()
parser.add_argument("--width", type=int, default=256)
parser.add_argument("--seq", type=int, default=1024)
parser.add_argument("--batch", type=int, default=256)
parser.add_argument("--chunk", type=int, default=2)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--law", default="real")
parser.add_argument("--optimizer", default="adamw")
parser.add_argument("--head-dim", type=int, default=64)
parser.add_argument("--variant", default="dense")
parser.add_argument("--threads", type=int, default=4)
parser.add_argument("--out", required=True)
args = parser.parse_args()
torch.set_num_threads(args.threads)
LR = 1e-6

cfg = rc.cfg_for(args.width, math.log2(LR), args.seed, args.batch, 1, args.seq, head_dim=args.head_dim,
                 variant=args.variant)
model, groups, info = rc.build(cfg)
model = model.double()
linears = {name: mod for name, mod in model.named_modules() if isinstance(mod, nn.Linear)}
second, mean, count = {}, {}, {}


def hook(name):
    def forward(mod, inputs, out):
        x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
        second[name] = second.get(name, 0) + x.T @ x
        mean[name] = mean.get(name, 0) + x.sum(0)
        count[name] = count.get(name, 0) + x.shape[0]
    return forward


handles = [mod.register_forward_hook(hook(name)) for name, mod in linears.items()]
rng = np.random.default_rng(1000 + args.seed)
positions = args.batch * args.seq
target_count = torch.zeros(cfg.vocab, dtype=torch.float64)
model.zero_grad(set_to_none=True)
start = time.time()
total = 0.0
for first in range(0, args.batch, args.chunk):
    x, y = rc.windows(rng, min(args.chunk, args.batch - first), args.seq, law=args.law)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction="sum") / positions
    loss.backward()
    total += float(loss)
    target_count += torch.bincount(y.flatten(), minlength=cfg.vocab).double()
    if first == 0:
        print("first chunk", time.time() - start, flush=True)
for handle in handles:
    handle.remove()
print("loss", total, "seconds", time.time() - start, flush=True)

for group in groups:
    group["weight_decay"] = 0.0
if args.optimizer == "adamw":
    optimizer = torch.optim.AdamW(groups)
else:
    from tensor_engine.torch_optim import EngineOptimizer
    optimizer = EngineOptimizer(groups)
before = {name: mod.weight.detach().clone() for name, mod in linears.items()}
grads = {name: mod.weight.grad.detach().clone() for name, mod in linears.items()}
optimizer.step()


def meeting(action2, n, level):
    """P_eff from A^2 = level (1 + (2/pi)(n-1)/P_eff), level = n<s>."""
    excess = action2 / level - 1
    return (2 / math.pi) * (n - 1) / excess if excess > 0 else math.inf


def rows(G, U, C, weights=None):
    n = G.shape[1]
    trace = float(C.diagonal().sum())
    norm = (G * G).sum(1)
    keep = norm > 0
    rayleigh = ((G @ C) * G).sum(1)[keep] / (norm[keep] * trace)
    quad = ((U @ C) * U).sum(1)
    w = torch.ones_like(norm) if weights is None else weights
    raw = float((rayleigh * w[keep]).sum() / w[keep].sum())
    level = float(((U * U) @ C.diagonal() * w).sum() / w.sum())    # the diagonal term sum_j u_ij^2 C_jj
    action = float((quad * w).sum() / w.sum())
    return {"rayleigh": 1 / max((raw - 1 / n) / (1 + 1 / n), 1e-300), "rayleigh_raw": 1 / raw,
            "step": meeting(action, n, level), "rows": int(keep.sum()), "of": int(keep.numel())}


result = {"args": vars(args), "loss": total, "matrices": {}}
for name, mod in linears.items():
    G, C = grads[name], second[name]
    n = G.shape[1]
    delta = (mod.weight.detach() - before[name]) / LR
    centred = C - torch.outer(mean[name], mean[name]) / count[name]
    eig = torch.linalg.eigvalsh(C).flip(0)
    eig_c = torch.linalg.eigvalsh(centred).flip(0)
    entry = {"n": n, "m": G.shape[0],
             "sign": rows(G, torch.sign(G), C), "executed": rows(G, delta, C),
             "sign_centred": rows(G, torch.sign(G), centred),
             "top_share": float(eig[0] / eig.sum()), "top_share_centred": float(eig_c[0] / eig_c.sum()),
             "pr": float(eig.sum() ** 2 / (eig * eig).sum()), "mean_share": 1 - float(eig_c.sum() / eig.sum()),
             "eps_saturation": float((G.abs() / (G.abs() + 1e-8)).mean()), "grad_rms": float(G.pow(2).mean().sqrt()),
             # mean-square own-output change per unit base lr, over rows and positions (the engine's lr factor included)
             "action_executed": float(((delta @ C) * delta).sum(1).mean()) / count[name],
             "input_ms": float(C.diagonal().sum()) / (n * count[name])}
    if name == "out":
        entry["sign_target_weighted"] = rows(G, torch.sign(G), C, weights=target_count)
        entry["absent_rows"] = float((target_count == 0).double().mean())
    result["matrices"][name] = entry
    print(name, "P_eff sign %.1f executed %.1f rayleigh %.1f | centred %.1f | top %.3f" % (
        entry["sign"]["step"], entry["executed"]["step"], entry["sign"]["rayleigh"],
        entry["sign_centred"]["step"], entry["top_share"]), flush=True)
with open(args.out, "w") as handle:
    json.dump(result, handle, indent=1)
