"""Claims 3-7 re-derived from the stored per-batch npz, independently of aggregate_text.py: cells rebuilt from the
re-drawn windows, post-stratified kappa, jackknife se and bias, blocks, plain-vs-stratified paired difference,
mechanism shares, and the engine's strata.cells / strata.pseudo on the same data."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/user/wt-stream")
from tensor_engine.tp import strata  # noqa: E402

D = Path("/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d")
K, POS, ROWS = 50304, 32, 256
BG = np.array([0, 1, 2, 4, 8, 16])
IN = np.array([0, 1, 3, 9, 33, 129])
SEEDS = [*range(300, 306), *range(310, 320), *range(320, 325)]
BLOCKS = {"A": range(300, 310), "B": range(310, 320), "C": range(320, 330)}


def cell(n_bg, n_in):
    return (np.searchsorted(BG, n_bg, side="right") - 1) * 6 + np.searchsorted(IN, n_in, side="right") - 1


def windows(stream, seed):
    gen = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(stream) - POS - 1, (2 * ROWS,), generator=gen)
    win = torch.stack([stream[s:s + POS + 1] for s in starts.tolist()])
    return starts.numpy(), win[:ROWS, :-1], win[:ROWS, 1:], win[ROWS:, :-1], win[ROWS:, 1:]


def stratified(bs, w, key):
    """sum_s w_s m_s with m_s pooled over bs; empty weighted cells go to the nearest non-empty n_in cell in the row
    (ties to the larger n_in). Returns (estimate, weight moved)."""
    w = np.array(w, dtype=float)
    vals = np.concatenate([b[key] for b in bs])
    cells = np.concatenate([b["cell"] for b in bs])
    tot = np.bincount(cells, weights=vals, minlength=36)
    n = np.bincount(cells, minlength=36)
    moved = 0.0
    for j in np.flatnonzero((n == 0) & (w > 0)):
        r = j // 6
        live = [c for c in range(6 * r, 6 * r + 6) if n[c] > 0]
        t = min(live, key=lambda c: (abs(c - j), -c))
        w[t] += w[j]
        moved += w[j]
        w[j] = 0
    m = np.where(n > 0, tot / np.maximum(n, 1), 0)
    return float((w * m).sum()), moved


def plain(bs, key):
    return float(np.mean([b[key].mean() for b in bs]))


def jack(bs, f):
    n = len(bs)
    full = f(bs)
    loo = np.array([f(bs[:i] + bs[i + 1:]) for i in range(n)])
    return full, math.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()), (n - 1) * (loo.mean() - full)


def main():
    s = json.loads((D / "text_strata.json").read_text())
    we, wm = np.asarray(s["w2_empirical"]).ravel(), np.asarray(s["w2"]).ravel()
    stream = torch.from_numpy(np.load(D / "data" / "stream.npy").astype(np.int64))
    data, mism, eng_mism, overlaps = {}, 0, 0, []
    for seed in SEEDS:
        z = dict(np.load(D / "runs" / "text" / f"batch_{seed}.npz"))
        z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
        starts, i_s, t_s, i_h, t_h = windows(stream, seed)
        of_in = torch.bincount(i_s.reshape(-1), minlength=K)
        pk, pc = torch.unique(i_s.reshape(-1) * K + t_s.reshape(-1), return_counts=True)
        key = (i_h * K + t_h).reshape(-1)
        at = torch.searchsorted(pk, key).clamp(max=len(pk) - 1)
        n_bg = torch.where(pk[at] == key, pc[at], 0).numpy()
        n_in = of_in[i_h.reshape(-1)].numpy()
        mism += int((n_bg != z["n_bg"]).sum() + (n_in != z["count"]).sum())
        z["cell"] = cell(n_bg, n_in)
        eng_mism += int((strata.cells(i_s, t_s, i_h, t_h, K).numpy() != z["cell"]).sum())
        st, he = np.sort(starts[:ROWS]), starts[ROWS:]
        idx = np.searchsorted(st, he)
        near = np.minimum(np.abs(he - st[np.clip(idx, 0, ROWS - 1)]), np.abs(he - st[np.clip(idx - 1, 0, ROWS - 1)]))
        overlaps.append(int((near <= POS).sum()))
        z["n_tgt"] = z["n_tgt"]
        data[seed] = z
    print(f"cells rebuilt from re-drawn windows: {mism} count mismatches vs npz; engine strata.cells mismatches "
          f"{eng_mism}; held windows overlapping a step window per batch: {overlaps}")
    bs = [data[k] for k in SEEDS]
    for wname, w in (("empirical", we), ("model", wm)):
        for role in ("out", "norm"):
            f = lambda b: stratified(b, w, f"b_{role}")[0] / stratified(b, w, f"a_{role}")[0]
            v, se, bias = jack(bs, f)
            line = f"[{wname}] kappa_{role} {v:.4f} ± {se:.4f} (jackknife bias est {bias:+.4f})"
            chi = 0.0
            for name, block in BLOCKS.items():
                sub = [data[k] for k in SEEDS if k in block]
                bse = se * math.sqrt(len(bs) / len(sub))
                chi += ((f(sub) - v) / bse) ** 2
                line += f"; {name}({len(sub)}) {f(sub):.4f}"
            print(line + f"; blocks chi2 {chi:.2f}")
    print(f"weight moved by collapse (pooled, empirical): {stratified(bs, we, 'a_out')[1]:.2e}; per block: " +
          ", ".join(f"{n} {stratified([data[k] for k in SEEDS if k in b], we, 'a_out')[1]:.2e}"
                    for n, b in BLOCKS.items()))
    for role in ("out", "norm"):
        fs = lambda b: stratified(b, we, f"b_{role}")[0] / stratified(b, we, f"a_{role}")[0]
        fp = lambda b: plain(b, f"b_{role}") / plain(b, f"a_{role}")
        vp, sep, _ = jack(bs, fp)
        dv, dse, _ = jack(bs, lambda b: fp(b) - fs(b))
        print(f"kappa_{role}: plain {vp:.4f} ± {sep:.4f}; plain - stratified {dv:+.4f} ± {dse:.4f} (paired jackknife,"
              f" {dv / dse:+.2f} sigma)")
    # mechanism: share of the n_bg >= 1 cells
    for key in ("a_out", "a_norm", "b_out", "b_norm"):
        vals = np.concatenate([b[key] for b in bs])
        cells = np.concatenate([b["cell"] for b in bs])
        m = np.bincount(cells, weights=vals, minlength=36) / np.maximum(np.bincount(cells, minlength=36), 1)
        print(f"{key}: share of n_bg>=1 cells {(we[6:] * m[6:]).sum() / (we * m).sum():.3f} (their weight "
              f"{we[6:].sum():.4f})")
    # engine pseudo rows (empirical and model weights): replica mean vs the stratified estimate; delta-method se
    for wname, w in (("empirical", we), ("model", wm)):
        keys = ("a_out", "b_out", "a_norm", "b_norm")
        rows = [torch.tensor(np.stack([b[k] for k in keys], 1)) for b in bs]
        labels = [torch.as_tensor(b["cell"]) for b in bs]
        found, moved = strata.pseudo(rows, labels, w.reshape(6, 6))
        mean = found.mean(0).numpy()
        mine = np.array([stratified(bs, w, k)[0] for k in keys])
        line = f"engine pseudo [{wname}]: max|replica mean - stratified|/|stratified| {np.abs(mean / mine - 1).max():.1e}"
        line += f", moved {moved:.2e}"
        # delta method on the pseudo rows vs on proper influence rows (cell counts' fluctuation removed)
        cells = torch.cat(labels)
        x = torch.cat(rows)
        n = torch.bincount(cells, minlength=36).double()
        msum = torch.zeros(36, 4, dtype=torch.float64).index_add_(0, cells, x)
        m = msum / n.clamp(min=1)[:, None]
        ww = torch.as_tensor(w).double()
        for j in torch.nonzero((n == 0) & (ww > 0)).reshape(-1).tolist():
            ww[j] = 0     # pooled: nothing collapses (checked by moved)
        R = len(bs)
        infl = torch.stack([((ww * R / n.clamp(min=1))[c][:, None] * (r - m[c])).sum(0) for r, c in zip(rows, labels)])
        infl = infl + torch.as_tensor(mean)
        for name, rr in (("pseudo", found), ("influence", infl)):
            for i, role in ((0, "out"), (2, "norm")):
                mu = rr.mean(0)
                g = torch.zeros(4, dtype=torch.float64)
                g[i], g[i + 1] = -mu[i + 1] / mu[i] ** 2, 1 / mu[i]
                d = (rr - mu) @ g
                line += f"; {name} se kappa_{role} {d.std().item() / math.sqrt(R):.4f}"
        print(line)


if __name__ == "__main__":
    main()
