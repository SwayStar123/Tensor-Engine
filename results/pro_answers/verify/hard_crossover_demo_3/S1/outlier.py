"""Which positions carry the cotangent energy of block 0's token readers during the transient? (CPU shape, seed 1.)

    python outlier.py OUT.jsonl --times 4,8,12,16,32
Per probe time, on 6 held-out batches of 8 x 128: per-position energy e_p of each read's output cotangent;
participation count (sum e)^2 / sum e^2; energy share by sequence position; P_N with all positions and with
sequence positions < CUT removed; the energy-weighted median token frequency.
"""
import argparse, json, math
import numpy as np, torch
import torch.nn.functional as F
from num_common import V, UNIGRAM, cfg2, data_fn, train2, windows

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--times", default="4,8,12,16,32")
a = ap.parse_args()
torch.set_num_threads(1)
TIMES = [int(t) for t in a.times.split(",")]
p = torch.from_numpy(np.load(UNIGRAM)).double()
p = p / p.sum()
cfg = cfg2(128, -8.0, a.seed, 8, 512, 16)
held = [windows(np.random.default_rng(777 + i), 8, val=True) for i in range(6)]
S = 128
open(a.out, "w").close()


def measure(t, model):
    if t not in TIMES:
        return
    blk = model.blocks[0]
    mods = {"wq": blk.mixer.wq, "wk": blk.mixer.wk, "wv": blk.mixer.wv, "w1": blk.mlp.w1}
    E = {k: [] for k in mods}
    hooks = []
    for k, m in mods.items():
        def fwd(mod, inp, out, k=k):
            out.register_hook(lambda g, k=k: E[k].append((g.detach() ** 2).sum(-1).double()))   # B x S
        hooks.append(m.register_forward_hook(fwd))
    ids = []
    for x, y in held:
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        ids.append(x)
    for h in hooks:
        h.remove()
    model.zero_grad(set_to_none=True)
    ids = torch.cat(ids)                       # N x S
    pv = p[ids]
    row = {"t": t}
    for k in mods:
        e = torch.cat(E[k])                    # N x S
        tot = float(e.sum())
        by_pos = e.sum(0) / tot
        r = {"participation": tot ** 2 / float((e * e).sum()), "positions": e.numel(),
             "share_pos0": float(by_pos[0]), "share_pos_lt4": float(by_pos[:4].sum()), "share_pos_lt16": float(by_pos[:16].sum()),
             "P_N_all": tot / float((e * pv).sum())}
        for cut in (1, 4, 16):
            r[f"P_N_pos_ge{cut}"] = float(e[:, cut:].sum()) / float((e[:, cut:] * pv[:, cut:]).sum())
        flat, pf = e.flatten(), pv.flatten()
        o = torch.argsort(pf)
        cum = torch.cumsum(flat[o], 0) / tot
        r["energy_median_p"] = float(pf[o][int((cum < 0.5).sum())])
        top = torch.argsort(flat, descending=True)[:5]
        r["top5"] = [(int(i) % S, float(flat[i] / tot), float(pf[i])) for i in top]
        row[k] = r
    with open(a.out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"t={t} " + " | ".join(f"{k}: PR {row[k]['participation']:.0f}/{row[k]['positions']} pos0 {row[k]['share_pos0']:.3f} <4 {row[k]['share_pos_lt4']:.3f} <16 {row[k]['share_pos_lt16']:.3f} "
          f"PN all {row[k]['P_N_all']:.0f} ge1 {row[k]['P_N_pos_ge1']:.0f} ge4 {row[k]['P_N_pos_ge4']:.0f} ge16 {row[k]['P_N_pos_ge16']:.0f}" for k in mods), flush=True)


train2(cfg, 512, max(TIMES), data_fn("real"), 1000 + a.seed, callback=measure)
