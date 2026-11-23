"""Shared-direction growth s_t per step on the shipped Engine arm (tiny shape). Check only, never an input.
usage: probe.py width log2lr steps_run sched_steps mode seed out.json [batch] [seq] [bias_lr_mult]"""
import sys, os, json, math, threading, time
os.environ["OMP_NUM_THREADS"] = "1"
SP = "<scratch>"
sys.path.insert(0, SP + "/work/TRAIN")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import common
from experiments.release.train import _schedule
torch.set_num_threads(1)
width, log2lr, run, sched, mode, seed, out = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), sys.argv[7]
B = int(sys.argv[8]) if len(sys.argv) > 8 else 8
S = int(sys.argv[9]) if len(sys.argv) > 9 else 64
bias_mult = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
common.SEQ = S
V = 50304
punigram = np.load(SP + "/work/DATA/unigram.npy")
perm = np.random.default_rng(99).permutation(V)


def synth(rng, count):
    if mode == "uniform":
        w = rng.integers(0, V, size=(count, S + 1))
    elif mode == "iid":
        w = rng.choice(V, size=(count, S + 1), p=punigram)
    elif mode == "perm":          # uniform unigram, next = perm[cur] w.p. 1/2 else uniform: learnable, no common mean
        w = np.empty((count, S + 1), dtype=np.int64)
        w[:, 0] = rng.integers(0, V, size=count)
        for t in range(S):
            keep = rng.random(count) < 0.5
            w[:, t + 1] = np.where(keep, perm[w[:, t]], rng.integers(0, V, size=count))
    w = torch.from_numpy(np.asarray(w, dtype=np.int64))
    return w[:, :-1], w[:, 1:]


def windows(rng, count, val=False):
    return common.windows(rng, count, val=val) if mode == "real" else synth(rng, count)


if mode == "real":
    p_ref = torch.from_numpy(punigram).float()
elif mode == "iid":
    p_ref = torch.from_numpy(punigram).float()
else:
    p_ref = torch.full((V,), 1.0 / V)

cfg = common.cfg_for(width, log2lr, seed, B, sched, head_dim=16)
model, groups, info = common.build(cfg)
if bias_mult > 0:
    model.out_bias = nn.Parameter(torch.zeros(V))
    groups = list(groups) + [{"params": [model.out_bias], "lr": 2 ** log2lr * bias_mult, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.0, "name": "bias"}]


def logits_of(x):
    z = model(x)
    return z + model.out_bias if bias_mult > 0 else z


opt = torch.optim.AdamW(groups)
init_lrs = [g["lr"] for g in opt.param_groups]
lin = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear)}
writers = [n for n in lin if n.endswith(".wo") or n.endswith(".w2")]
held = windows(np.random.default_rng(4242), 32, val=True)
rng = np.random.default_rng(1000 + seed)
rows = []
prev = {}


def stats(x):
    x = x.reshape(-1, x.shape[-1]).double()
    m = x.mean(0)
    e = float((x * x).sum(1).mean())
    cov = x.T @ x / x.shape[0]
    top = float(torch.linalg.eigvalsh(cov)[-1])
    return float(m @ m) / e, top / e, m, e


def probe(step):
    cap_in, cap_out, hs = {}, {}, []
    for n, m in lin.items():
        def lh(mod, i, o, n=n):
            cap_in[n] = i[0].detach()
            cap_out[n] = o.detach()
        hs.append(m.register_forward_hook(lh))
    fin = {}
    def fhook(mod, i, o):
        i[0].retain_grad()
        fin["x"] = i[0]
    hs.append(model.norm.register_forward_hook(fhook))
    x, y = held
    z = logits_of(x)
    loss = F.cross_entropy(z.flatten(0, 1), y.flatten())
    loss.backward()
    for h in hs:
        h.remove()
    row = {"t": step, "loss": float(loss)}
    with torch.no_grad():
        pi = torch.softmax(z.flatten(0, 1).double(), -1)
        pibar = pi.mean(0)
        row["inv_sum_pibar2"] = 1 / float((pibar ** 2).sum())
        pr = p_ref.double()
        nz = pr > 0
        row["KL_p_pibar"] = float((pr[nz] * (pr[nz].log() - pibar[nz].clamp_min(1e-300).log())).sum())
        row["mean_sum_pi2"] = float((pi ** 2).sum(1).mean())
        d = fin["x"].grad.reshape(-1, width).double()
        dm = d.mean(0)
        row["gamma"] = float(dm @ dm) / float((d * d).sum(1).mean())
        s, top, m, e = stats(fin["x"].detach())
        row["s_final"], row["top_final"], row["e_final"] = s, top, e
        u = m / m.norm()
        row["share"], row["top"], row["contrib"], row["coh"] = {}, {}, {}, {}
        for n in lin:
            sh, tp, mean_in, en = stats(cap_in[n])
            row["share"][n], row["top"][n] = sh, tp
            if n in writers:
                mo = cap_out[n].reshape(-1, width).double().mean(0)
                row["contrib"][n] = [float(mo @ u), float(mo.norm())]
            if n in prev and n != "out":
                dW = (lin[n].weight.detach() - prev[n]).double()
                eta = float(dW.abs().max())
                act = dW @ mean_in
                row["coh"][n] = [float(act.pow(2).mean().sqrt()), eta * float(mean_in.abs().sum()), eta]
        emb = model.tok(x).reshape(-1, width).double().mean(0)
        row["contrib"]["tok"] = [float(emb @ u), float(emb.norm())]
        hbar = cap_in["out"].reshape(-1, width).double().mean(0)
        bvec = lin["out"].weight.detach().double() @ hbar
        row["CE_unigram_bias"] = float(-(pr * torch.log_softmax(bvec, 0)).sum())
        row["bias_std"] = float(bvec.std())
    for n in lin:
        prev[n] = lin[n].weight.detach().clone()
    model.zero_grad(set_to_none=True)
    rows.append(row)
    print(f"t {step:3d} loss {row['loss']:.3f} s_fin {row['s_final']:.4f} top {row['top_final']:.3f} gamma {row['gamma']:.4f} KL {row['KL_p_pibar']:.3f} 1/Spi2 {row['inv_sum_pibar2']:.0f} CEb {row['CE_unigram_bias']:.3f}", flush=True)


t0 = time.time()
cum = 0.0
for step in range(run + 1):
    probe(step)
    rows[-1]["cum_lr"] = cum
    if step == run:
        break
    sc = _schedule(step, sched, cfg.warmup_frac, cfg.final_lr_frac)
    cum += sc
    for g, l0 in zip(opt.param_groups, init_lrs):
        g["lr"] = l0 * sc
    opt.zero_grad(set_to_none=True)
    x, y = windows(rng, B)
    loss = F.cross_entropy(logits_of(x).flatten(0, 1), y.flatten())
    loss.backward()
    opt.step()
json.dump({"config": {"width": width, "log2lr": log2lr, "sched": sched, "mode": mode, "seed": seed, "B": B, "S": S, "bias_mult": bias_mult}, "rows": rows}, open(out, "w"))
print("done", time.time() - t0)
