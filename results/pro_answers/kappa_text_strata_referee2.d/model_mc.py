"""Claim 1/2 check: Monte Carlo of the stated model (step pairs i.i.d. from the stream's bigram law, held pair an
independent draw) against the enumerated w2, and an independent real-window sampler (torch randint, as run_batch.py)
against w2_empirical. Also circular vs linear bigram law."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D = Path("/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d")
K, N, ROWS, POS = 50304, 8192, 256, 32
BG = np.array([0, 1, 2, 4, 8, 16])
IN = np.array([0, 1, 3, 9, 33, 129])


def cellidx(n_bg, n_in):
    return (np.searchsorted(BG, n_bg, side="right") - 1) * 6 + np.searchsorted(IN, n_in, side="right") - 1


def tally(i_s, t_s, i_h, t_h):
    of_in = np.bincount(i_s, minlength=K)
    pk, pc = np.unique(i_s * K + t_s, return_counts=True)
    key = i_h * K + t_h
    pos = np.clip(np.searchsorted(pk, key), 0, len(pk) - 1)
    n_bg = np.where(pk[pos] == key, pc[pos], 0)
    return np.bincount(cellidx(n_bg, of_in[i_h]), minlength=36) / len(key)


def main(batches):
    s = json.loads((D / "text_strata.json").read_text())
    w2, we, wse = (np.asarray(s[k]).ravel() for k in ("w2", "w2_empirical", "w2_empirical_se"))
    stream = np.load(D / "data" / "stream.npy").astype(np.int64)
    lin = stream[:-1] * K + stream[1:]
    pairs, cnt = np.unique(lin, return_counts=True)
    circ_extra = stream[-1] * K + stream[0]
    print(f"distinct linear bigrams {len(pairs)}; circular adds pair {circ_extra} "
          f"(already present: {bool(np.isin(circ_extra, pairs))})")
    cdf = np.cumsum(cnt / cnt.sum())
    rng = np.random.default_rng(12345)
    mc = np.zeros((batches, 36))
    for b in range(batches):
        draw = pairs[np.minimum(np.searchsorted(cdf, rng.random(2 * N)), len(pairs) - 1)]
        mc[b] = tally(draw[:N] // K, draw[:N] % K, draw[N:] // K, draw[N:] % K)
    m, se = mc.mean(0), mc.std(0, ddof=1) / np.sqrt(batches)
    z = np.where(se > 0, (m - w2) / np.where(se > 0, se, 1), 0)
    print(f"model MC ({batches} batches) vs enumerated w2: max|z| {np.abs(z).max():.2f}, chi2 {np.sum(z[se > 0] ** 2):.1f}"
          f" on {int((se > 0).sum())} cells; max|diff| {np.abs(m - w2).max():.2e}")
    # independent real-window sampler: torch generator as run_batch.py, seeds disjoint from the runs
    st = torch.from_numpy(stream)
    re = np.zeros((batches, 36))
    for b in range(batches):
        gen = torch.Generator().manual_seed(900000 + b)
        starts = torch.randint(0, len(st) - POS - 1, (2 * ROWS,), generator=gen)
        win = (st[starts[:, None] + torch.arange(POS + 1)]).numpy()
        re[b] = tally(win[:ROWS, :-1].ravel(), win[:ROWS, 1:].ravel(), win[ROWS:, :-1].ravel(), win[ROWS:, 1:].ravel())
    rm, rse = re.mean(0), re.std(0, ddof=1) / np.sqrt(batches)
    tot = np.sqrt(rse ** 2 + wse ** 2)
    zz = np.where(tot > 0, (rm - we) / np.where(tot > 0, tot, 1), 0)
    print(f"real-window resample ({batches}) vs w2_empirical: max|z| {np.abs(zz).max():.2f}, "
          f"chi2 {np.sum(zz[tot > 0] ** 2):.1f} on {int((tot > 0).sum())} cells")
    d = we - w2
    order = np.argsort(-np.abs(d))[:4]
    print("largest model-vs-empirical cells (cell, empirical-model, z):",
          [(divmod(int(c), 6), f"{d[c]:+.2e}", f"{d[c] / max(wse[c], 1e-12):.0f}") for c in order])
    print(f"total variation model vs empirical {0.5 * np.abs(d).sum():.2e}")
    np.savez(Path(__file__).with_name("model_mc.npz"), mc=mc, re=re)


if __name__ == "__main__":
    main(int(sys.argv[1]))
