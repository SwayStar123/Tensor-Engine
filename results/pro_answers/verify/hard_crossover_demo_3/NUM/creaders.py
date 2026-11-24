"""Task C: block 0's token readers along the Engine arm at the CPU shape (B 8, S 128, lr 2^-8, T 128, head dim 16).
At t in TIMES (weights after t updates): held-out input stats of b0.wq (= wk, wv input) and b0.w1 (= w3 input) with
round 2's spike.input_stats (unweighted P_x, mean share); the training batch's in-batch P300 P_eff of wq, wk, wv, w1
(probe stats.inbatch + corr, row mean and pooled); embedding-row statistics. Rows appended to C.jsonl.

    python creaders.py WIDTH SEED
"""
import json, math, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from num_common import cfg2, windows, _schedule, arms, UNIGRAM, SEQ

sys.path.insert(0, "<scratch>/ref3/probe/results/pro_answers/verify/probe_demo_fans")
from stats import inbatch, corr, inv

width, seed = int(sys.argv[1]), int(sys.argv[2])
TIMES = {0, 8, 16, 32, 64, 128}
STEPS, BATCH, HEAD_DIM, HELD, TOP = 128, 8, 16, 16, 2000
cfg = cfg2(width, -8.0, seed, BATCH, STEPS, HEAD_DIM, ema_halflife=8)
model, groups, info = arms.build(cfg, fast=True)
opt = torch.optim.AdamW(groups)
init_lrs = [g["lr"] for g in opt.param_groups]
blk = model.blocks[0]
mods = {"wq": blk.mixer.wq, "wk": blk.mixer.wk, "wv": blk.mixer.wv, "w1": blk.mlp.w1}
caps = {}
for n, m in mods.items():
    m.register_forward_pre_hook(lambda mod, inp, n=n: caps.__setitem__(n, inp[0].detach().reshape(-1, inp[0].shape[-1])))
held = [windows(np.random.default_rng(12345 + i), HELD, val=True) for i in (0, 1)]
p = torch.from_numpy(np.load(UNIGRAM)).double()
p = p / p.sum()
top = torch.argsort(p, descending=True)[:TOP]
ptop = p[top] / p[top].sum()


def input_stats(XA, XB):
    """round 2 spike.input_stats: mean share and the unweighted P_x from two independent held-out halves."""
    X = torch.cat([XA, XB]).double()
    n = X.shape[1]
    m = X.mean(0)
    ms = float((X * X).sum(1).mean())
    A, B = XA.double(), XB.double()
    s, sh = float((A * A).sum() / (A.shape[0] * n)), float((B * B).sum() / (B.shape[0] * n))
    q = ((A @ B.T / n) ** 2).sum(1)
    inv_u = float(q.mean()) / (B.shape[0] * s * sh) - 1 / n
    return {"s_share": float(m @ m) / ms, "P_x": 1 / inv_u if inv_u > 0 else math.inf}


@torch.no_grad()
def held_stats():
    halves = []
    model.eval()
    for x, _ in held:
        got = {"wq": [], "w1": []}
        for i in range(0, len(x), 4):
            model(x[i:i + 4])
            for n in got:
                got[n].append(caps[n])
        halves.append({n: torch.cat(v) for n, v in got.items()})
    model.train()
    return {n: input_stats(halves[0][n], halves[1][n]) for n in ("wq", "w1")}


@torch.no_grad()
def emb_stats():
    E = model.tok.weight.detach().double()
    Eh = E / E.norm(dim=1, keepdim=True)
    mu = p @ Eh
    T = Eh[top]
    K = (T @ T.T) ** 2
    K.fill_diagonal_(0)
    n = E.shape[1]
    return {"mean_share_unigram": float(mu @ mu), "offdiag_gram_energy_top2000_n": float(ptop @ K @ ptop) * n,
            "rownorm_unigram_mean": float(p @ E.norm(dim=1))}


rng = np.random.default_rng(seed)
t0 = time.time()
for step in range(STEPS + 1):
    x, y = windows(rng, BATCH)
    if step in TIMES:
        row = {"width": width, "seed": seed, "t": step, "held": held_stats(), "emb": emb_stats()}
    s =_schedule(min(step, STEPS - 1), STEPS, cfg.warmup_frac, cfg.final_lr_frac)
    for g, l0 in zip(opt.param_groups, init_lrs):
        g["lr"] = l0 * s
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss.backward()
    if step in TIMES:
        row["inbatch"] = {}
        for n, m in mods.items():
            X = caps[n].double()
            G = m.weight.grad.double()
            r_row, r_pool = inbatch(G, X.T @ X)
            row["inbatch"][n] = {"P_eff_in_row": inv(corr(r_row, X.shape[1])), "P_eff_in_pool": inv(corr(r_pool, X.shape[1]))}
        row["loss"] = float(loss)
        row["wall_s"] = time.time() - t0
        with open("C.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)
    if step < STEPS:           # t = 128: in-batch stats on one more stream batch, no update
        opt.step()
