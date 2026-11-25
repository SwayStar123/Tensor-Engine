"""Per-batch jackknife influence of the stratified kappa (outliers, the window-overlap batch 300) and per-cell
frequency of the 21 run batches against the weights."""
import json

import numpy as np

from estimator import D, SEEDS, cell, stratified

s = json.loads((D / "text_strata.json").read_text())
we, wse = np.asarray(s["w2_empirical"]).ravel(), np.asarray(s["w2_empirical_se"]).ravel()
bs = []
for seed in SEEDS:
    z = dict(np.load(D / "runs" / "text" / f"batch_{seed}.npz"))
    z["b_norm"] = z["b_norm_coh"] + z["b_perp"]
    z["cell"] = cell(z["n_bg"], z["count"])
    bs.append(z)
for role in ("out", "norm"):
    f = lambda b: stratified(b, we, f"b_{role}")[0] / stratified(b, we, f"a_{role}")[0]
    full = f(bs)
    infl = np.array([(len(bs) - 1) * (full - f(bs[:i] + bs[i + 1:])) for i in range(len(bs))])
    zi = (infl - infl.mean()) / infl.std(ddof=1)
    print(f"kappa_{role}: per-batch influence z: " + " ".join(f"{k}:{v:+.1f}" for k, v in zip(SEEDS, zi)))
    print(f"   kurtosis of influences {((zi ** 4).mean()):.2f} (normal 3); without batch 300: {f(bs[1:]):.4f}")
fbar = np.array([np.mean([(b["cell"] == j).mean() for b in bs]) for j in range(36)])
sd = wse * np.sqrt(2000) / np.sqrt(len(bs))
z = np.where(sd > 0, (fbar - we) / np.where(sd > 0, sd, 1), 0)
np.set_printoptions(precision=1, suppress=True, linewidth=150)
print("21 run batches' cell frequencies vs empirical weights, z (sampler per-batch sd / sqrt 21):")
print(z.reshape(6, 6))
print(f"chi2 (diagonal) {np.sum(z ** 2):.1f} on {(sd > 0).sum()} cells")
re = np.load("model_mc.npz")["re"]          # 1500 independent real-window batches' cell frequencies
live = np.flatnonzero(re.std(0) > 0)[1:]
cov = np.cov(re[:, live].T) / len(bs)
d = (fbar - we)[live]
print(f"full-covariance chi2 of the run batches' frequencies vs weights: {d @ np.linalg.solve(cov, d):.1f} on "
      f"{len(live)} dof")
