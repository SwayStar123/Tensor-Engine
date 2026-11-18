"""Validation only: one (arm, arch, width) base-lr sweep on the online source; one JSON line per (lr, seed) run with the
terminal held-out excess CE (absolute_lr/lm_sweep.py's protocol: B 16, 1000 steps, 50 warmup steps then constant)."""
import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from arms import BATCH, BETAS, STEPS, build
from source import VOCAB, Source

WARMUP = 50


def loss_fn(net, x):
    return F.cross_entropy(net(x[:, :-1]).reshape(-1, VOCAB), x[:, 1:].reshape(-1))


def train(arm, arch, width, lr, seed, builder=build):
    src = Source()
    net, groups = builder(arm, arch, width, seed, lr)
    opt = torch.optim.Adam(groups, betas=BETAS)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1.0, (t + 1) / WARMUP))
    rng = np.random.default_rng(seed)
    eval_x = src.sample(512, np.random.default_rng(999))
    h_star = src.entropy(eval_x)
    curve = []
    for step in range(1, STEPS + 1):
        loss = loss_fn(net, src.sample(BATCH, rng))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            return dict(excess=math.inf, curve=curve, diverged=step)
        if step % 250 == 0:
            with torch.no_grad():
                curve.append((step, float(loss_fn(net, eval_x)) - h_star))
    final = curve[-1][1]
    return dict(excess=final if math.isfinite(final) else math.inf, curve=curve, diverged=None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=("sp", "mup", "engine"))
    ap.add_argument("arch", choices=("dense", "gdn", "kda"))
    ap.add_argument("width", type=int)
    ap.add_argument("--log2-lrs", required=True, help="comma-separated log2 base lrs (half-octave lattice)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for seed in (int(s) for s in a.seeds.split(",")):
        for k in (float(x) for x in a.log2_lrs.split(",")):
            t0 = time.time()
            r = train(a.arm, a.arch, a.width, 2.0 ** k, seed)
            r.update(arm=a.arm, arch=a.arch, width=a.width, log2_lr=k, seed=seed, seconds=round(time.time() - t0, 1))
            with open(a.out, "a") as f:
                f.write(json.dumps(r) + "\n")
            print(a.arm, a.arch, a.width, k, seed, r["excess"], r["seconds"], flush=True)
