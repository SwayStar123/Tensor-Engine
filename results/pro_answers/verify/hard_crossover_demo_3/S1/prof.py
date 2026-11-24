"""Per-token profiles of block 0's token readers along the shipped Engine arm (CPU shape; a mechanism check).

    python prof.py OUT.jsonl --width 128 --head-dim 16 --seed 1 --stop 64 [--held 24]
At each probe time, on held-out real windows (no optimizer step): per token u
  nu2_q, nu2_k : mean-square of W_q x_u, W_k x_u per head relative to init (exact, all V tokens)
  E_u          : cotangent energy per occurrence at each read's output (wq, wk, wv, w1)
  D_u^A, D_u^B : token-aggregated cotangents on two disjoint halves (signal profile by cross products)
and the embedding statistics (mean share of normed rows over the unigram, 1/P_x - 1/n over the table).
"""
import argparse, json, math, time, os
import numpy as np, torch
import torch.nn.functional as F
from num_common import V, UNIGRAM, cfg2, data_fn, train2, windows

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--width", type=int, default=128)
ap.add_argument("--head-dim", type=int, default=16)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--lr", type=float, default=-8.0)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--stop", type=int, default=64)
ap.add_argument("--held", type=int, default=24)
ap.add_argument("--times", default="0,2,4,8,16,32,64")
a = ap.parse_args()
torch.set_num_threads(1)
TIMES = [int(t) for t in a.times.split(",") if int(t) <= a.stop]
p = torch.from_numpy(np.load(UNIGRAM)).double()
p = p / p.sum()
cfg = cfg2(a.width, a.lr, a.seed, a.batch, 512, a.head_dim)        # the demo's 512-step schedule (10-step warmup)
held = [windows(np.random.default_rng(777 + i), 8, val=True) for i in range(a.held)]
READS = ("wq", "wk", "wv", "w1")
EDGES = np.array([0, 1e-6, 1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1.0])
bins = torch.from_numpy(np.digitize(p.numpy(), EDGES) - 1)
nu0 = {}


def per_token_norms(model):
    blk = model.blocks[0]
    with torch.no_grad():
        x = blk.attn_norm(model.tok.weight).float()
        out = {}
        for k, lin, heads in (("q", blk.mixer.wq, blk.mixer.heads), ("k", blk.mixer.wk, blk.mixer.kv_heads)):
            o = lin(x).view(V, heads, -1)
            out[k] = (o * o).mean(-1).double()            # V x heads mean square
        xs = x.double()
        n = xs.shape[1]
        mean = (p[:, None] * xs).sum(0)
        ms = float((p * (xs * xs).sum(1)).sum())
        C = (xs * p[:, None]).T @ xs
        emb = {"mean_share": float(mean @ mean) / ms, "inv_Px_minus_1n": float((C * C).sum()) / ms ** 2 - 1 / n,
               "row_ms": float(ms / n), "top_eig": float(torch.linalg.eigvalsh(C)[-1]) / ms}
    return out, emb


@torch.no_grad()
def block0_stats(model):
    """w1's input (mean share, top eigen-share, unweighted P_x), the attention write a_p against the embedding, and
    block 0's attention pattern (effective attended count, self weight, attention received by key-token frequency)."""
    from tensor_engine.primitives.rope import rotary
    blk = model.blocks[0]
    X, A, recv, rc, natt, selfw = [], [], torch.zeros(len(EDGES) - 1), torch.zeros(len(EDGES) - 1), [], []
    for x, _ in held[:4]:
        e = model.tok(x)
        z = blk.attn_norm(e)
        a = blk.mixer(z)
        X.append(blk.mlp_norm(e + a).reshape(-1, e.shape[-1]).double())
        A.append(torch.stack([(a * a).mean(-1).flatten(), (e * e).mean(-1).flatten()], 1))
        A_mean = a.reshape(-1, a.shape[-1])
        mx = blk.mixer
        B, S, _ = z.shape
        q = F.rms_norm(mx.wq(z).view(B, S, mx.heads, mx.head_dim), (mx.head_dim,))
        k = F.rms_norm(mx.wk(z).view(B, S, mx.kv_heads, mx.head_dim), (mx.head_dim,))
        q, k = rotary(q), rotary(k)
        k = k.repeat_interleave(mx.heads // mx.kv_heads, dim=2)
        lg = torch.einsum("bphd,bshd->bhps", q, k) / math.sqrt(mx.head_dim)
        lg = lg.masked_fill(~torch.ones(S, S, dtype=torch.bool).tril(), float("-inf"))
        w = torch.softmax(lg, -1)                                  # B, H, p, s
        natt.append(float((1 / (w * w).sum(-1))[:, :, 32:].mean()))
        selfw.append(float(torch.diagonal(w, dim1=-2, dim2=-1)[:, :, 32:].mean()))
        got = (w.mean(1).sum(1) / (S - torch.arange(S))).flatten()    # attention received per later query, per key
        b = bins[x.flatten()]
        recv.index_add_(0, b, got.float())
        rc.index_add_(0, b, torch.ones_like(got, dtype=torch.float32))
        X[-1] = (X[-1], A_mean.double())
    Xs = torch.cat([v[0] for v in X])
    As = torch.cat([v[1] for v in X])
    Pn, n = Xs.shape
    C = Xs.T @ Xs / Pn
    tr = float(C.diagonal().sum())
    mean = Xs.mean(0)
    am = As.mean(0)
    sq = torch.cat(A)
    return {"w1in": {"mean_share": float(mean @ mean) / tr, "top_eig": float(torch.linalg.eigvalsh(C)[-1]) / tr,
                     "P_xu": 1 / (float((C * C).sum()) / tr ** 2 - 1 / n - 1 / Pn)},
            "attn": {"a_ms_over_e_ms": float(sq[:, 0].mean() / sq[:, 1].mean()),
                     "a_mean_share": float(am @ am) / float((As * As).sum(1).mean()),
                     "N_att": float(np.mean(natt)), "self": float(np.mean(selfw)),
                     "recv_bins": [float(r / c) if c > 0 else None for r, c in zip(recv, rc)]}}


def binned(val, weight):
    """weight-averaged val per frequency bin."""
    o = []
    for b in range(len(EDGES) - 1):
        sel = bins == b
        w = weight[sel].sum()
        o.append(float((val[sel] * weight[sel]).sum() / w) if w > 0 else None)
    return o


def measure(t, model):
    if t not in TIMES:
        return
    t0 = time.time()
    blk = model.blocks[0]
    mods = {"wq": blk.mixer.wq, "wk": blk.mixer.wk, "wv": blk.mixer.wv, "w1": blk.mlp.w1}
    norms, emb = per_token_norms(model)
    if t == 0:
        nu0.update({k: v.mean() for k, v in norms.items()})
    E = {k: torch.zeros(V, dtype=torch.float64) for k in READS}
    D = {k: [torch.zeros(V, m.out_features), torch.zeros(V, m.out_features)] for k, m in mods.items()}
    cnt = [torch.zeros(V, dtype=torch.float64), torch.zeros(V, dtype=torch.float64)]
    Hn = torch.zeros(V, dtype=torch.float64)
    state = {}
    hooks = []
    for k, m in mods.items():
        def fwd(mod, inp, out, k=k):
            def bwd(g, k=k):
                g2 = g.detach().reshape(-1, g.shape[-1])
                E[k].index_add_(0, state["ids"], (g2 * g2).sum(1).double())
                D[k][state["half"]].index_add_(0, state["ids"], g2)
            out.register_hook(bwd)
        hooks.append(m.register_forward_hook(fwd))
    def stream(mod, inp):
        Hn.index_add_(0, state["ids"], (inp[0].detach().reshape(-1, inp[0].shape[-1]) ** 2).mean(1).double())
    hooks.append(model.norm.register_forward_pre_hook(stream))
    loss = 0.0
    for i, (x, y) in enumerate(held):
        state["ids"], state["half"] = x.flatten(), i % 2
        cnt[i % 2].index_add_(0, state["ids"], torch.ones(x.numel(), dtype=torch.float64))
        model.zero_grad(set_to_none=True)
        l = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        l.backward()
        loss += float(l) / len(held)
    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none=True)
    c = cnt[0] + cnt[1]
    P = float(c.sum())
    row = {"t": t, "loss": loss, "emb": emb, "P": P, "secs": None}
    row.update(block0_stats(model))
    for k in ("q", "k"):
        nu2 = norms[k] / nu0[k]                          # V x heads
        row[f"nu2_{k}_bins"] = binned(nu2.mean(1), p)
        row[f"nu2_{k}_top8"] = [float(v) for v in nu2.mean(1)[torch.argsort(p, descending=True)[:8]]]
        w = (1 / nu2).mean(1)
        row[f"PN_from_nu_{k}"] = float((p * w).sum() / (p * p * w).sum())     # table form, sigma_u^2 = 1/nu_u^2
    row["Hn_bins"] = binned(Hn / c.clamp(min=1), c)
    for k in READS:
        e = E[k] / c.clamp(min=1)                         # energy per occurrence
        tot = float(E[k].sum())
        row[f"{k}_e_bins"] = [None if v is None else v * P / tot for v in binned(e, c)]
        row[f"{k}_PN"] = tot / float((E[k] * p).sum())                        # sum_p e_p / sum_p e_p p_{v_p}
        both = (cnt[0] > 0) & (cnt[1] > 0)
        cross = (D[k][0][both].double() * D[k][1][both].double()).sum(1)      # c^A c^B mu_u^2 (unbiased)
        mu2 = cross / (cnt[0][both] * cnt[1][both])
        pb = p[both]
        S2, S3 = float((pb ** 2 * mu2).sum()), float((pb ** 3 * mu2).sum())
        row[f"{k}_PG"] = S2 / S3 if S3 > 0 and S2 > 0 else None
        noise = tot / P
        row[f"{k}_rho2_at_P1024"] = 1024 * S2 / noise
        row[f"{k}_mu2_bins"] = [None if v is None else v / noise for v in binned(torch.zeros(V, dtype=torch.float64).index_put((both.nonzero().flatten(),), mu2), p * both)]
    row["secs"] = time.time() - t0
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"t={t} loss {loss:.3f} share {emb['mean_share']:.5f} w1in {row['w1in']} attn {row['attn']} | " + " ".join(f"{k}: PN {row[k+'_PN']:.0f} PG {row[k+'_PG'] if row[k+'_PG'] is None else round(row[k+'_PG'],1)}" for k in READS)
          + f" | PN(nu) q {row['PN_from_nu_q']:.0f} k {row['PN_from_nu_k']:.0f} | {row['secs']:.0f}s", flush=True)


if os.path.exists(a.out):
    os.remove(a.out)
t0 = time.time()
model, losses, sched, _, _ = train2(cfg, 512, a.stop, data_fn("real"), 1000 + a.seed, callback=measure)
print("sched", [round(s, 3) for s in sched[:12]], "Lambda", {t: round(sum(sched[:t]), 2) for t in TIMES}, f"total {time.time()-t0:.0f}s")
