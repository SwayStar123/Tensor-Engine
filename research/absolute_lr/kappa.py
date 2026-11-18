"""kappa_g at init: the RMS logit step per unit base constant along group g's frozen-preconditioner Adam update
u_g = g_B / (sqrt(v) + eps) (a minibatch gradient, v = gbar^2 + Var/B from per-sequence gradients), by a central
difference in float64 on a held-out probe batch; RMS over minibatches. Hypothesis 2's ratios are r_g = 1 / kappa_g.
"""
import argparse
import json

import numpy as np
import torch

from lm_kernel import ARCHS, build, flat_grad, group_of, loss_fn
from source import Source


def kappas(arch: str, seed: int, batch: int = 16, n_noise: int = 128, n_batches: int = 4, eps: float = 1e-4):
    torch.set_num_threads(2)
    net = build(arch, seed)
    src = Source()
    named = list(net.named_parameters())
    params = [p for _, p in named]
    x = src.sample(n_noise, np.random.default_rng(40_000 + seed))
    g = torch.stack([flat_grad(params, loss_fn(net, x[i : i + 1])) for i in range(n_noise)])
    precond = 1 / ((g.mean(0) ** 2 + g.var(0) / batch).sqrt() + 1e-8)
    net = net.double()
    params = list(net.parameters())
    base = [p.detach().clone() for p in params]
    probe = src.sample(64, np.random.default_rng(50_000 + seed))[:, :-1]
    groups = sorted({group_of(n) for n, _ in named})
    sq = {gr: 0.0 for gr in groups}
    rng = np.random.default_rng(60_000 + seed)
    for _ in range(n_batches):
        xb = src.sample(batch, rng)
        step = (flat_grad(params, loss_fn(net, xb)).float() * precond).double().split([p.numel() for p in params])
        for gr in groups:
            outs = []
            for sign in (1, -1):
                with torch.no_grad():
                    for (name, _), p, b, d in zip(named, params, base, step):
                        p.copy_(b + sign * eps * d.view_as(p) if group_of(name) == gr else b)
                    outs.append(net(probe))
            sq[gr] += float(((outs[0] - outs[1]) / (2 * eps)).pow(2).mean()) / n_batches
    with torch.no_grad():
        for p, b in zip(params, base):
            p.copy_(b)
    return {gr: sq[gr] ** 0.5 for gr in groups}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", default="logs/kappa.json")
    a = ap.parse_args()
    res = {arch: {s: kappas(arch, int(s)) for s in a.seeds.split(",")} for arch in ARCHS}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    for arch, by_seed in res.items():
        for gr in by_seed["0"]:
            vals = [by_seed[s][gr] for s in by_seed]
            print(f"{arch:6s} {gr:10s} kappa {np.mean(vals):.4g} +- {np.std(vals):.2g}")
