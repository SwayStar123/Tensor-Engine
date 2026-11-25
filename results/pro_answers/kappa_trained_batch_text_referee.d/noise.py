"""Referee: predicted 20-batch held-frequency noise of (plain - stratified) from the real per-batch cell-frequency
covariance (3000 fresh real batches) and the pooled stratum means; vs the observed difference."""
import numpy as np, glob
D = "/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d"
BG = [0, 1, 2, 4, 8, 16, 10 ** 9]; IN = [0, 1, 3, 9, 33, 129, 10 ** 9]
zs = [dict(np.load(f)) for f in sorted(glob.glob(f"{D}/runs/text/batch_3*.npz"))]
cell = np.concatenate([(np.searchsorted(BG, z["n_bg"], side="right") - 1) * 6 + np.searchsorted(IN, z["count"], side="right") - 1 for z in zs])
fb = np.load("w_real_perbatch.npy"); w = fb.mean(0); cov = np.cov(fb.T)
real20 = np.bincount(cell, minlength=36) / len(cell)
for key in ("a_out", "a_norm"):
    v = np.concatenate([z[key] for z in zs])
    m = np.array([v[cell == j].mean() if (cell == j).any() else 0 for j in range(36)])
    strat = (w * m).sum()
    obs = (real20 * m).sum() - strat
    sd = np.sqrt(m @ cov @ m / len(zs))
    print(f"{key}: stratified {strat:.5g}; realised-freq minus true-weight term {obs:+.4g} "
          f"(= {obs / strat:+.2%}); predicted sd over 20 batches {sd:.3g} -> z {obs / sd:+.2f}")
