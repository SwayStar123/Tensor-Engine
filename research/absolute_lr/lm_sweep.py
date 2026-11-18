"""Validation only: Adam base-lr sweeps on the online source (fresh batches), terminal held-out excess CE.

One JSON line per (arch, lr, seed) run. --save-at k1,k2 also stores (model, Adam v-hat) checkpoints for lm_kernel.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from lm_kernel import build, group_of, loss_fn
from source import Source

BETAS = (0.9, 0.99)
CLASSES = {"embed": "embed", "head": "head", "gains": "gains", "mix_qkv": "mix", "mix_out": "mix", "mix_gates": "mix",
           "mlp_in": "mlp", "mlp_out": "mlp"}


def multipliers(net, arch, seed, mode, mults):
    """Per-parameter lr factor: mode 'uniform' (1), 'kappa' (hypothesis 2: 1 / kappa_g at this seed's init, kappa.py)
    or 'engine' (the engine's Adam lr multipliers at the release trace bases, engine_rules.py), times a class factor."""
    if mode == "kappa":
        kappa = json.load(open("logs/kappa.json"))[arch][str(seed)]
    if mode == "engine":
        engine = json.load(open("logs/engine_rules.json"))[arch]["arms"]["params"]
    out = []
    for name, p in net.named_parameters():
        g = group_of(name)
        base = {"uniform": 1.0, "kappa": 1 / kappa[g] if mode == "kappa" else None,
                "engine": engine[name]["lr_multiplier"] if mode == "engine" else None}[mode]
        out.append((p, base * mults.get(CLASSES[g], 1.0)))
    return out


def train(arch, lr, seed, steps, batch, warmup, eval_every=100, save_at=(), save_prefix=None, mode="uniform",
          mults=None):
    torch.set_num_threads(1)
    src = Source()
    net = build(arch, seed)
    groups = [{"params": [p], "lr": lr * m} for p, m in multipliers(net, arch, seed, mode, mults or {})]
    opt = torch.optim.Adam(groups, betas=BETAS, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / warmup))
    rng = np.random.default_rng(seed)
    eval_x = src.sample(512, np.random.default_rng(999))
    h_star = src.entropy(eval_x)
    curve = []

    def evaluate():
        with torch.no_grad():
            return float(loss_fn(net, eval_x)) - h_star

    for step in range(1, steps + 1):
        loss = loss_fn(net, src.sample(batch, rng))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            return dict(excess=math.inf, curve=curve, diverged=step)
        if step in save_at:
            v = torch.cat([(opt.state[p]["exp_avg_sq"] / (1 - BETAS[1] ** step)).reshape(-1)
                           for p in net.parameters()])
            torch.save({"model": net.state_dict(), "v": v, "step": step}, f"{save_prefix}_k{step}.pt")
        if step % eval_every == 0:
            curve.append((step, evaluate()))
    final = curve[-1][1] if curve and curve[-1][0] == steps else evaluate()
    return dict(excess=final if math.isfinite(final) else math.inf, curve=curve, diverged=None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch")
    ap.add_argument("--lrs", required=True, help="comma-separated")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--save-at", default="")
    ap.add_argument("--save-prefix", default=None)
    ap.add_argument("--mode", choices=("uniform", "kappa", "engine"), default="uniform")
    ap.add_argument("--mults", default="{}", help="class factors, e.g. '{\"mlp\": 2}'")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    save_at = tuple(int(k) for k in a.save_at.split(",") if k)
    for seed in (int(s) for s in a.seeds.split(",")):
        for lr in (float(x) for x in a.lrs.split(",")):
            t0 = time.time()
            r = train(a.arch, lr, seed, a.steps, a.batch, a.warmup, save_at=save_at, save_prefix=a.save_prefix,
                      mode=a.mode, mults=json.loads(a.mults))
            r.update(arch=a.arch, lr=lr, seed=seed, mode=a.mode, mults=json.loads(a.mults), steps=a.steps, batch=a.batch, warmup=a.warmup,
                     seconds=round(time.time() - t0, 1))
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(a.arch, lr, seed, r["excess"], r["seconds"], flush=True)
