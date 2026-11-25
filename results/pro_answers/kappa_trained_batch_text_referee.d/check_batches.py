"""Referee: regenerate each text batch's windows by seed, verify stored coincidence counts, measure window overlap,
realised stratum frequencies vs weights, own post-stratified estimator + delete-one-batch jackknife, and the
plain-minus-stratified difference with its jackknife se."""
import json
import sys
import numpy as np
import torch

D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
K, ROWS, POS = 50304, 256, 32
BG = [0, 1, 2, 4, 8, 16, 10 ** 9]
IN = [0, 1, 3, 9, 33, 129, 10 ** 9]
SEEDS = {"A": range(300, 305), "B": range(310, 320), "C": range(320, 325)}

stream = torch.from_numpy(np.load(f"{D}/data/stream.npy").astype(np.int64))
strata = json.load(open(f"{D}/text_strata.json"))
W = {"model": np.array(strata["w2"]).ravel(), "emp": np.array(strata["w2_empirical"]).ravel()}
if len(sys.argv) > 1:
    W["mine"] = np.load(sys.argv[1]).ravel()

bat = {}
for blk, ss in SEEDS.items():
    for s in ss:
        z = dict(np.load(f"{D}/runs/text/batch_{s}.npz"))
        gen = torch.Generator().manual_seed(s)
        st = torch.randint(0, len(stream) - POS - 1, (2 * ROWS,), generator=gen).numpy()
        win = stream.numpy()[st[:, None] + np.arange(POS + 1)]
        i_s, t_s, i_h, t_h = win[:ROWS, :-1].ravel(), win[:ROWS, 1:].ravel(), win[ROWS:, :-1].ravel(), win[ROWS:, 1:].ravel()
        n_in = np.bincount(i_s, minlength=K)[i_h]
        from collections import Counter
        bc = Counter(zip(i_s.tolist(), t_s.tolist()))
        n_bg = np.array([bc.get(p, 0) for p in zip(i_h.tolist(), t_h.tolist())])
        assert np.array_equal(n_in, z["count"]) and np.array_equal(n_bg, z["n_bg"]), s
        # overlap: held window sharing stream positions with any step window
        sst, hst = st[:ROWS], st[ROWS:]
        ov = (np.abs(hst[:, None] - sst[None]) <= POS).any(1)
        ovs = (np.abs(sst[:, None] - sst[None]) <= POS).sum() - ROWS
        # held positions whose 4-gram prefix ending at the position occurs in the step batch (copy-like context)
        z["cell"] = (np.searchsorted(BG, n_bg, side="right") - 1) * 6 + np.searchsorted(IN, n_in, side="right") - 1
        z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
        z["ovl"] = np.repeat(ov, POS)
        z["block"] = blk
        bat[s] = z
        print(f"seed {s}: counts verified; held windows overlapping a step window {ov.sum()}, step-step overlaps {ovs // 2}")


def post(bs, w, key):
    vals = np.concatenate([z[key] for z in bs])
    cells = np.concatenate([z["cell"] for z in bs])
    m = np.array([vals[cells == j].mean() if (cells == j).any() else np.nan for j in range(len(w))])
    miss = np.isnan(m) & (w > 0)
    wl = w.copy()
    wl[miss] = 0  # drop & renormalise (alternative to author's neighbour collapse)
    return np.nansum(wl * m) / wl.sum()


def plain(bs, key):
    return np.mean([z[key].mean() for z in bs])


def jack(bs, f):
    n = len(bs)
    loo = np.array([f(bs[:i] + bs[i + 1:]) for i in range(n)])
    return f(bs), np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()), loo


out = {}
for wn, w in W.items():
    for blk in [*SEEDS, "pooled"]:
        bs = [bat[s] for s in (range(300, 325) if blk == "pooled" else SEEDS[blk]) if s in bat]
        r = {}
        for role in ("out", "norm"):
            r[f"k_{role}"] = jack(bs, lambda b: post(b, w, f"b_{role}") / post(b, w, f"a_{role}"))[:2]
            r[f"k_{role}_plain"] = jack(bs, lambda b: plain(b, f"b_{role}") / plain(b, f"a_{role}"))[:2]
            r[f"diff_{role}"] = jack(bs, lambda b: plain(b, f"b_{role}") / plain(b, f"a_{role}")
                                     - post(b, w, f"b_{role}") / post(b, w, f"a_{role}"))[:2]
            # per-batch ratio spread (alternative se: mean of per-batch post-stratified kappas)
            per = np.array([post([z], w, f"b_{role}") / post([z], w, f"a_{role}") for z in bs])
            r[f"k_{role}_perbatch_mean"] = (per.mean(), per.std(ddof=1) / np.sqrt(len(per)))
        for key in ("a_out", "b_out", "a_norm", "b_norm"):
            r[key] = jack(bs, lambda b: post(b, w, key))[:2]
        print(wn, blk, len(bs), " ".join(f"{k} {v[0]:.4g}±{v[1]:.2g}" for k, v in r.items()))
        out[f"{wn}/{blk}"] = {k: list(map(float, v)) for k, v in r.items()}

# realised stratum frequencies in the 20 batches vs weights; per-batch frequency spread
cells = np.stack([np.bincount(z["cell"], minlength=36) / len(z["cell"]) for z in bat.values()])
f, fse = cells.mean(0), cells.std(0, ddof=1) / np.sqrt(len(cells))
print("cell  model  emp2000  realised20 (se)  z(real-emp)")
for j in np.flatnonzero((W["emp"] > 1e-4) | (f > 0)):
    print(f"bg{BG[j // 6]} in{IN[j % 6]}  {W['model'][j]:.5f} {W['emp'][j]:.5f} {f[j]:.5f} ({fse[j]:.1e}) "
          f"{(f[j] - W['emp'][j]) / fse[j]:+.1f}")
chi = ((f - W["emp"]) ** 2 / np.maximum(fse, 1e-12) ** 2)[W["emp"] > 1e-4].sum()
print("chi2 realised vs emp weights over", (W["emp"] > 1e-4).sum(), "cells:", chi)
allz = list(bat.values())
ov = np.concatenate([z["ovl"] for z in allz])
print("fraction of held positions in windows overlapping a step window:", ov.mean())
for key in ("a_out", "a_norm"):
    v = np.concatenate([z[key] for z in allz])
    print(key, "mean overlapping", v[ov].mean() if ov.any() else None, "non-overlapping", v[~ov].mean(),
          "share of total from overlapping", v[ov].sum() / v.sum())
# claim 4
nbg = np.concatenate([z["n_bg"] for z in allz])
for wn in ("model", "emp"):
    w = W[wn]
    seen = np.arange(36) >= 6
    for key in ("a_out", "a_norm"):
        tot = post(allz, w, key)
        vals = np.concatenate([z[key] for z in allz])
        cl = np.concatenate([z["cell"] for z in allz])
        m = np.array([vals[cl == j].mean() if (cl == j).any() else 0 for j in range(36)])
        print(wn, key, "share from n_bg>=1:", (w * m)[seen].sum() / tot, "weight n_bg>=1:", w[seen].sum())
print("raw fraction n_bg>=1 among held tokens:", (nbg >= 1).mean())
json.dump(out, open("/tmp/claude-0/ref_text/check_batches.json", "w"), indent=1)
