# F200-V28 report: muP-optimal lr approaches its width limit with a systematic O(1/n) shift

Design and predictions: `PREREG.md` (committed before the main runs). Code: `run.py`, `analyze.py`; raw per-seed loss
grids and `summary.json` in `out/`. 40 seeds x 8 widths (64..8192) x 21 lrs per set, 4 CPU cores, ~25 min.

u* = log2 of the per-seed optimal lr (eta; SGD lr = eta*n, Adam lr = eta). No seed dropped anywhere.

| set | m(64) | m(8192) | sd exponent p | A | c1 (1/n) +- SE | z | const-model p | 1/n-model p | c2 (n^-1/2) +- SE |
|---|---|---|---|---|---|---|---|---|---|
| Adam, Gaussian | -5.174 | -5.287 | -0.488 | 1.29 | 8.0 +- 1.2 | 6.6 | <1e-4 | 0.60 | 0.35 +- 0.33 |
| SGD, Gaussian | -1.427 | -1.615 | -0.475 | 1.40 | 13.4 +- 1.4 | 9.4 | <1e-4 | 0.61 | 0.43 +- 0.40 |
| Adam, orthogonal (control) | -5.175 | -5.316 | -0.504 | 1.21 | 8.4 +- 1.2 | 7.1 | <1e-4 | 0.84 | 0.05 +- 0.29 |

- Fluctuation: sd(u*) * sqrt(n) is flat (Adam 1.1-1.8, SGD 1.3-2.0, orth 1.07-1.34): centred O_P(n^-1/2), as both predict.
- Drift: the seed-mean optimum rises at small width (+0.11 log2 = 8% for Adam, +0.19 = 14% for SGD at n=64);
  c0 + c1/n fits (p 0.6-0.84), the constant model is rejected, and an added n^-1/2 mean term is consistent with 0.
  Preregistered H_shift pattern holds in all three sets; H_TP's (|z| < 2) fails in all three. Power: MDE |c1| ~ 3.6-4.3.
- Exploratory (not preregistered): the argmin of the seed-averaged loss curve shows the same drift (within 0.01 log2),
  so the shift is in the expected loss landscape, not an artefact of averaging per-seed argmins.
- Control: orthogonal features barely reduce the fluctuation (A ratio 0.94, so (A ratio)^2 ~ 0.88) and leave c1 unchanged
  (ratio 1.05 +- 0.2); the two preregistered mechanisms predict ~0.88 vs 1 and are not separable at this power.
  Orthogonal rows (exact norm) also change the limit itself (c0 -5.317 vs -5.285), as expected for a different init law.

Caveats: one task, one data stream, fixed 400 steps; seeds vary init only. The papers are not in `docs/papers/`, so
their claims are the task's paraphrase. A systematic 1/n term in E[u*] is the generic second-order prediction (a mean
shift from the O(1/n) correction to the limit and from the variance of the n^-1/2 term), so "no O(1/n) shift" may be a
statement about the centred fluctuation only; that reading should be checked against 2612.01449's TeX.
