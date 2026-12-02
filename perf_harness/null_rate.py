"""Null calibration of the gate's noise margin at the operating point, from a seed pool (seed_pool.py): the pool mean
stands for each row's true slope; n seeds are drawn with replacement (a bootstrap of the pool's law), jointly for every
row (their dependence kept),
and a row "fails" when |mean - truth| exceeds its margin (`Check.margin`: Student t at the part's split level, df n - 1,
times se). Reports the family-wise rate (any row failing; the gate promises ERROR_RATE) and the summed per-row rate,
with Monte Carlo standard errors. Paired rows only (pooled rows are gated by jackknife pseudo-values).
Also each row's rate at 0.05 (its spread over rows: a row's t is calibrated if near 0.05).
usage: python null_rate.py TAG MODEL AXIS DESIGN N LEVEL [DRAWS]"""
import glob
import math
import pickle
import sys

import numpy as np
from scipy import stats

import tensor_engine.validate as V

tag, model, axis, design, n, level = sys.argv[1:7]
n, level = int(n), float(level)
draws = int(sys.argv[7]) if len(sys.argv) > 7 else 20000
stem = f"{model.replace(' ', '_')}__{axis}__{design}__"
parts = [pickle.load(open(p, "rb")) for p in
         sorted(glob.glob(f"results/pool/{tag}/{stem}*.pkl"), key=lambda p: int(p.rsplit("__", 1)[1][:-4]))]
x, ratios = np.asarray(parts[0]["x"]), parts[0]["ratios"]
keys = sorted(set.intersection(*(set(p["data"][ratios[0]]) for p in parts)) - set(parts[0]["varying"]))
slopes = []
for key in keys:
    values = np.hstack([np.asarray([p["data"][r][key] for r in ratios], dtype=float) for p in parts])
    if (values > 0).all() and np.isfinite(values).all():
        slopes.append(V.seed_slopes(x, values, V._POWER.get(key[0], 1), varying=False))
S = np.asarray(slopes)          # rows x pool seeds
rows, pool = S.shape
truth = S.mean(axis=1, keepdims=True)
k, k05 = stats.t.ppf(1 - level / 2, n - 1), stats.t.ppf(0.975, n - 1)
rng = np.random.default_rng(0)
any_fail, fails, at05 = 0, 0, np.zeros(rows)
for _ in range(draws):
    pick = rng.choice(pool, n, replace=True)
    sub = S[:, pick]
    se = sub.std(axis=1, ddof=1) / math.sqrt(n)
    t = np.abs(sub.mean(axis=1) - truth[:, 0]) / np.where(se > 0, se, np.inf)
    any_fail += bool((t > k).any())
    fails += int((t > k).sum())
    at05 += t > k05
fw, summed = any_fail / draws, fails / draws
print(f"{model} {axis} {design}: pool {pool} seeds, {rows} paired rows, n {n}, level {level:.2e} (k {k:.2f}); "
      f"family-wise {fw:.4f} +- {math.sqrt(fw * (1 - fw) / draws):.4f}, summed per-row {summed:.4f} "
      f"(nominal {rows * level:.4f}); per-row rate at 0.05: median {np.median(at05 / draws):.3f} "
      f"[10% {np.quantile(at05 / draws, 0.1):.3f}, 90% {np.quantile(at05 / draws, 0.9):.3f}, max {(at05 / draws).max():.3f}]")
