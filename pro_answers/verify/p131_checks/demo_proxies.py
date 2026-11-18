"""The answer's theory-only predictions of the base lr at init (no training run), per architecture and seed.

  onestep  §11.2: c = A/Q along Adam's first update (sign of the batch gradient), held-out loss, true Hessian; base-lr
           units (divided by the warmup's first-step factor). A one-step optimum, not a horizon optimum.
  Droot    §3.2 (6) in parameter space with Adam's frozen linear response (§9.2, P0 = 1/sqrt(v0)): the joint operator
           C = P^1/2 G P^1/2 (G the GGN of the CE on a pilot set, all groups together = one global multiplier),
           h = P^1/2 g, D(c) = H_eff <h, exp(-2 c H_eff C) h> by Lanczos from h, noise q = tr(P Sigma_B)/4 at init (25),
           root D(c) = q. H_eff = sum of the schedule's lr factors (my reading of "horizon" under a schedule).
  additive model (Q)'s additive group risk: argmin_c sum_g R_g(c), each R_g from its own group alone (issue 3 control).
Usage: python demo_proxies.py SEED PILOT KS GROUPS ARCH...  (KS comma-separated Lanczos depths; GROUPS 0/1)
  -> results/proxies.jsonl
"""
import json
import math
import sys
import time

import numpy as np
import torch
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import brentq, minimize_scalar

from demo_common import BATCH, STEPS, Frozen, batch, ce, lr_at, make_model, pilot_set, val_set
from demo_run import frozen_precond

torch.set_num_threads(1)


def flat(ts):
    return torch.cat([t.reshape(-1) for t in ts]).double()


def unflat(v, like):
    out, i = {}, 0
    for n, p in like.items():
        out[n] = v[i:i + p.numel()].view_as(p).to(p.dtype)
        i += p.numel()
    return out


class GGN:
    def __init__(self, model, x, y, chunk=64):
        self.model, self.fz, self.x, self.y, self.chunk = model, Frozen(model), x, y, chunk
        self.params = dict(model.named_parameters())
        self.ntok = y.numel()

    def grad(self):
        self.model.zero_grad()
        tot = 0
        for i in range(0, len(self.x), self.chunk):
            l = ce(self.model(self.x[i:i + self.chunk]), self.y[i:i + self.chunk]) * self.y[i:i + self.chunk].numel() / self.ntok
            l.backward()
        return flat([p.grad for p in self.params.values()])

    def mv(self, v):
        tan = unflat(v, self.fz.p0)
        out = torch.zeros_like(v)
        for i in range(0, len(self.x), self.chunk):
            xb = self.x[i:i + self.chunk]
            f0, t = self.fz.logits(tan, xb)
            p = f0.softmax(-1)
            w = (p * t - p * (p * t).sum(-1, keepdim=True)) / self.ntok
            logits = self.model(xb)
            g = torch.autograd.grad(logits, list(self.params.values()), grad_outputs=w.to(logits.dtype))
            out += flat(g)
        return out


def lanczos(mv, h, k):
    """k-step Lanczos with full reorthogonalisation from h. Returns rule(j): (nodes, weights) of the j-node Gauss rule
    for <h, f(C) h>, for every prefix j <= the steps taken."""
    Q = [h / h.norm()]
    a, b = [], []
    for j in range(k):
        w = mv(Q[-1])
        a.append(float(w @ Q[-1]))
        for _ in range(2):
            for q in Q:
                w = w - (w @ q) * q
        bj = float(w.norm())
        if j == k - 1 or bj < 1e-12 * abs(a[0]):
            break
        b.append(bj)
        Q.append(w / bj)

    def rule(j):
        j = min(j, len(a))
        lam, U = eigh_tridiagonal(np.array(a[:j]), np.array(b[:j - 1]))
        return np.clip(lam, 0, None), float(h @ h) * U[0] ** 2
    return rule


def droot(lam, wt, q, Heff):
    D = lambda c: Heff * np.sum(wt * np.exp(-2 * c * Heff * lam))
    if D(0) <= q:
        return 0.0
    hi = 1e-6
    while D(hi) > q:
        hi *= 2
    return brentq(lambda c: D(c) - q, 0, hi, xtol=1e-14, rtol=1e-10)


def bias(lam, wt, c, Heff):
    s = 2 * c * Heff * lam
    f = np.where(s > 1e-12, -np.expm1(-s) / np.where(lam > 0, lam, 1), 2 * c * Heff)
    return -0.5 * np.sum(wt * f)


def noise_trace(model, P, seed, k=32):
    gen = torch.Generator().manual_seed(20_000 + seed)
    gs = []
    for _ in range(k):
        x, y = batch(gen, BATCH)
        model.zero_grad()
        ce(model(x), y).backward()
        gs.append(flat([p.grad for p in model.parameters()]))
    G = torch.stack(gs)
    return 0.25 * float((flat(P.values()) * G.var(0)).sum())


def onestep(model, seed, nb=8):
    gen = torch.Generator().manual_seed(30_000 + seed)
    xv, yv = val_set(128)
    params = list(model.parameters())
    out = []
    for _ in range(nb):
        x, y = batch(gen, BATCH)
        model.zero_grad()
        ce(model(x), y).backward()
        u = [-torch.sign(p.grad) for p in params]
        lv = ce(model(xv), yv)
        g = torch.autograd.grad(lv, params, create_graph=True)
        A = -sum((gi * ui).sum() for gi, ui in zip(g, u))
        Hu = torch.autograd.grad(sum((gi * ui).sum() for gi, ui in zip(g, u)), params)
        Q = sum((hi * ui).sum() for hi, ui in zip(Hu, u))
        out.append((A.item(), Q.item()))
    A, Q = np.mean([o[0] for o in out]), np.mean([o[1] for o in out])
    return A / Q / lr_at(0, 1.0), A, Q


def groups(model):
    g = {}
    for n, p in model.named_parameters():
        if n.startswith("tok"):
            k = "embed"
        elif n.startswith("out"):
            k = "head"
        elif "norm" in n and "mixer" not in n:
            k = "norms"
        elif ".mlp." in n:
            k = "mlp"
        else:
            blk = model.blocks[int(n.split(".")[1])].mixer
            k = "attention" if type(blk).__name__ == "Attention" else "delta"
        g.setdefault(k, []).append(n)
    return g


def main():
    seed, pilot, ks, do_groups = int(sys.argv[1]), int(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")], sys.argv[4] == "1"
    archs = sys.argv[5:]
    Heff = sum(lr_at(s, 1.0) for s in range(STEPS))
    for arch in archs:
        t0 = time.time()
        model = make_model(arch, seed)
        P = frozen_precond(model, seed)
        Pf = flat(P.values())
        xp, yp = pilot_set(pilot)
        op = GGN(model, xp, yp)
        g = op.grad()
        q = noise_trace(model, P, seed)
        sq = Pf.sqrt()
        mv = lambda v: sq * op.mv(sq * v)
        rec = dict(arch=arch, seed=seed, pilot=pilot, Heff=Heff, q=q)
        rule = lanczos(mv, sq * g, max(ks))
        for k in ks:
            rec[f"Droot_k{k}"] = droot(*rule(k), q, Heff)
        lam, wt = rule(max(ks))
        rec["Droot"] = rec[f"Droot_k{max(ks)}"]
        rec["lam_max"], rec["lam_min_node"] = float(lam.max()), float(lam.min())
        rec["onestep"], rec["A1"], rec["Q1"] = onestep(model, seed)
        if do_groups:
            gs, rg = groups(model), {}
            idx, i = {}, 0
            for n, p in model.named_parameters():
                idx[n] = (i, i + p.numel())
                i += p.numel()
            for name, members in gs.items():
                mask = torch.zeros_like(Pf)
                for n in members:
                    mask[idx[n][0]:idx[n][1]] = 1
                lam_g, wt_g = lanczos(lambda v: mask * sq * op.mv(sq * mask * v), mask * sq * g, max(ks))(max(ks))
                q_g = noise_trace_masked(model, P, seed, mask)
                rg[name] = (lam_g, wt_g, q_g)
                rec[f"alone_{name}"] = droot(lam_g, wt_g, q_g, Heff)
            tot = lambda c: sum(bias(l, w, c, Heff) + c * qq for l, w, qq in rg.values())
            joint = lambda c: bias(lam, wt, c, Heff) + c * q
            grid = 2.0 ** np.arange(-16, 0.01, 0.125)
            rec["additive_Q"] = float(grid[int(np.argmin([tot(c) for c in grid]))])
            rec["joint_grid"] = float(grid[int(np.argmin([joint(c) for c in grid]))])
        rec["secs"] = time.time() - t0
        print(json.dumps(rec), flush=True)
        with open("results/proxies.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")


def noise_trace_masked(model, P, seed, mask, k=32):
    gen = torch.Generator().manual_seed(20_000 + seed)
    gs = []
    for _ in range(k):
        x, y = batch(gen, BATCH)
        model.zero_grad()
        ce(model(x), y).backward()
        gs.append(flat([p.grad for p in model.parameters()]))
    G = torch.stack(gs)
    return 0.25 * float((flat(P.values()) * mask * G.var(0)).sum())


if __name__ == "__main__":
    main()
