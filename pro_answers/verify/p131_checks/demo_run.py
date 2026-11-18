"""One training run of the P131 demo ladder; prints one JSON line.

kinds (each removes one more of the answer's issues; all use the same data order, schedule, AdamW betas/eps/wd):
  true  the network, AdamW                                         (the sweep: validation only)
  F1    frozen features (linearised at init), true CE, AdamW        (issue 4 removed)
  F2    F1 with Adam's preconditioner frozen at init, P0=1/sqrt(v0)  (issue 1 removed: linear optimizer response)
  F3    F2 with the CE replaced by its GGN quadratic at init         (non-quadratic loss removed)
  F4    F3 with minibatch noise frozen at init (additive): grad = pilot quadratic grad at d + (batch grad - pilot grad) at 0
        (issue 2 removed: this is the answer's (27)-class model with Adam's frozen linear response)
"""
import argparse
import json
import math
import time

import torch

from demo_common import (BETAS, BATCH, EPS, STEPS, WD, Frozen, batch, ce, lr_at, make_model, pilot_set, val_set)


def quad_loss(f0, t, y):
    """GGN quadratic of the mean CE at logits f0 along logit tangent t."""
    p = f0.softmax(-1)
    g = p - torch.nn.functional.one_hot(y, p.shape[-1]).to(p.dtype)
    lin = (g * t).sum(-1)
    quad = 0.5 * ((p * t * t).sum(-1) - (p * t).sum(-1) ** 2)
    return ce(f0, y) + (lin + quad).mean()


def frozen_precond(model, seed, k=32):
    """v0_j = E[g_j^2] over k minibatches at init (Adam's second moment if gradients stayed at init)."""
    gen = torch.Generator().manual_seed(10_000 + seed)
    acc = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
    for _ in range(k):
        x, y = batch(gen, BATCH)
        model.zero_grad()
        ce(model(x), y).backward()
        for n, p in model.named_parameters():
            acc[n] += p.grad ** 2 / k
    # coordinates never hit in the k batches (rare tokens' embedding rows, ~0.5% of tok.weight) have v0 = 0 and an
    # unbounded frozen response (Adam's real step is bounded by ~lr/sqrt(1-beta2)): they get the tensor's largest finite P
    out = {}
    for n, v in acc.items():
        P = 1.0 / (v.sqrt() + EPS)
        hit = v > 0
        out[n] = torch.where(hit, P, P[hit].max()) if hit.any() and not hit.all() else P
    return out


def run(kind, arch, lr, seed):
    torch.set_num_threads(1)
    model = make_model(arch, seed)
    gen = torch.Generator().manual_seed(seed)
    xv, yv = val_set()
    t0 = time.time()
    if kind == "true":
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=BETAS, eps=EPS, weight_decay=WD)
        for s in range(STEPS):
            for gp in opt.param_groups:
                gp["lr"] = lr_at(s, lr)
            x, y = batch(gen, BATCH)
            opt.zero_grad()
            loss = ce(model(x), y)
            if not torch.isfinite(loss):
                return dict(kind=kind, arch=arch, lr=lr, seed=seed, val=float("inf"), diverged=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            val = sum(ce(model(xv[i:i + 64]), yv[i:i + 64]).item() for i in range(0, len(xv), 64)) / (len(xv) // 64)
        return dict(kind=kind, arch=arch, lr=lr, seed=seed, val=val, secs=time.time() - t0)

    fz = Frozen(model)
    d = {n: torch.zeros_like(p, requires_grad=True) for n, p in fz.p0.items()}
    P = frozen_precond(model, seed) if kind != "F1" else None
    m = {n: torch.zeros_like(p) for n, p in d.items()}
    v = {n: torch.zeros_like(p) for n, p in d.items()}
    if kind == "F4":
        xp, yp = pilot_set(64)
        zr = {n: torch.zeros_like(p, requires_grad=True) for n, p in d.items()}
        f0p, tp = fz.logits(zr, xp)
        gpil0 = torch.autograd.grad(quad_loss(f0p, tp, yp), list(zr.values()))
    for s in range(STEPS):
        x, y = batch(gen, BATCH)
        if kind in ("F1", "F2"):
            f0, t = fz.logits(d, x)
            loss = ce(f0 + t, y)
            grads = torch.autograd.grad(loss, list(d.values()))
        elif kind == "F3":
            f0, t = fz.logits(d, x)
            loss = quad_loss(f0, t, y)
            grads = torch.autograd.grad(loss, list(d.values()))
        else:  # F4: deterministic pilot curvature at d, additive noise frozen at init
            f0p, tp = fz.logits(d, xp)
            loss = quad_loss(f0p, tp, yp)
            gd = torch.autograd.grad(loss, list(d.values()))
            zb = {n: torch.zeros_like(p, requires_grad=True) for n, p in d.items()}
            f0b, tb = fz.logits(zb, x)
            gb0 = torch.autograd.grad(quad_loss(f0b, tb, y), list(zb.values()))
            grads = [a + b - c for a, b, c in zip(gd, gb0, gpil0)]
        if not torch.isfinite(loss):
            return dict(kind=kind, arch=arch, lr=lr, seed=seed, val=float("inf"), diverged=True)
        eta = lr_at(s, lr)
        with torch.no_grad():
            for (n, p), g in zip(d.items(), grads):
                m[n].mul_(BETAS[0]).add_(g, alpha=1 - BETAS[0])
                mh = m[n] / (1 - BETAS[0] ** (s + 1))
                if P is None:
                    v[n].mul_(BETAS[1]).addcmul_(g, g, value=1 - BETAS[1])
                    upd = mh / ((v[n] / (1 - BETAS[1] ** (s + 1))).sqrt() + EPS)
                else:
                    upd = mh * P[n]
                p.sub_(eta * WD * (fz.p0[n] + p))
                p.sub_(eta * upd)
    out = dict(kind=kind, arch=arch, lr=lr, seed=seed, secs=None)
    with torch.no_grad():
        vals, quads = [], []
        for i in range(0, len(xv), 64):
            f0, t = fz.logits({n: p.detach() for n, p in d.items()}, xv[i:i + 64])
            vals.append(ce(f0 + t, yv[i:i + 64]).item())
            quads.append(quad_loss(f0, t, yv[i:i + 64]).item())
    out.update(val=sum(vals) / len(vals), val_quad=sum(quads) / len(quads), secs=time.time() - t0)
    if not math.isfinite(out["val"] if kind in ("F1", "F2") else out["val_quad"]):
        out["diverged"] = True
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind")
    ap.add_argument("arch")
    ap.add_argument("lr", type=float)
    ap.add_argument("seed", type=int)
    a = ap.parse_args()
    print(json.dumps(run(a.kind, a.arch, a.lr, a.seed)), flush=True)
