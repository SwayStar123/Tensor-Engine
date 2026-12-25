# F200-V36 report: seed variance reduction for width-transfer lr sweeps (todo O3)

Preregistered in `PREREG.md` (committed before the sweep). Reproduce: `python run.py --seeds 0-15 --out runs.jsonl`,
`python run.py --seeds 1000-1063 --aux --out aux.jsonl`, `python analyze.py runs.jsonl aux.jsonl` (`analysis.txt`,
`summary.json`). 896 full runs (2 arms x 4 widths x 7 lrs x 16 seeds, CPU) + 3584 step-1 covariate runs.

## Result

Per-seed variance factor var_I / var_design, closed form (delta method), 90% seed-bootstrap interval:

| estimand | P (paired / CRN) | I+CV(step-1 update size) | P+CV(step-1 update size) |
|---|---|---|---|
| lr* engine, w64 / 128 / 256 / 512 | 3.1 / 2.4 / 4.0 / 2.9 (each CI > 1) | 0.9 / 0.7 / 0.8 / 1.2 | 2.5 / 2.0 / 3.6 / 2.8 |
| lr* sp, w64 / 128 | 1.9 [1.3,3.9] / 1.5 [1.0,2.4] | 1.0 / 1.2 | 2.4 / 1.6 |
| lr* drift engine w64->512 | 5.2 [2.9,10.1] | 1.0 [0.7,1.2] | 3.1 [1.7,5.9] |
| lr* drift sp w64->128 | 2.4 [1.3,4.6] | 1.0 [0.8,1.3] | 2.7 [1.7,4.8] |
| loss diff engine-sp, w64 / 128 / 256 / 512 | 3.4 / 5.7 / 10.0 / 4.0 (each CI > 1) | 0.9-1.0 | 3.5 / 3.5 / 2.8 / 2.5 |

Seeds per arm for a 95% CI (z = 1.96, not loosened): n = ceil(1.96^2 sd^2 / h^2), sd per seed from `summary.json`.

| estimand (h) | independent | paired | paired+CV |
|---|---|---|---|
| loss diff (0.01 nats), worst width | 15 | 5 | 6 |
| loss diff (0.005 nats), worst width | 60 | 17 | 24 |
| lr* drift engine (0.25 oct / 0.1 oct) | 3 / 18 | 1 / 4 | 1 / 6 |
| lr* per width, worst (0.1 oct) | sp w64: 22 | 12 | 10 |

**Paired seeds (common random numbers: one seed fixes init and data stream across every arm, width and lr) cut the
seeds needed 2-10x**, largest for the arm difference and the width drift, smallest for a single-width lr* where the
fit's contrasts are within-seed already. **The step-1 control variate gives no gain**: measured per-cell corr(final
loss, step-1 logit update size) is +0.20 (loss0: +0.07), so the closed form 1/(1-rho^2) is 1.04; measured 0.7-1.2,
CIs spanning 1; on top of pairing it removes the shared component pairing already cancels and costs the
cross-fitting and E C error, so P+CV <= P. Bootstrap and closed form agree to ~10% everywhere (the delta method holds
at n = 16; this checks the linearisation on the same data, not an independent replication).

## Deviations and caveats

- Engine arm: rules parsed from the shipped golden `deep / adam / default` (`sigma`, `mu` width exponents), not a
  live trace: `trace` refuses attention without the compiled verified core (not buildable in budget here).
- An optimum at the grid edge is not estimated (as `fit_optimum`): SP at w256/w512 sits below 2^-11 (its grid,
  placed from a w64 smoke, missed), so SP drift is w64->128 only.
- CV beta is 2-fold cross-fitted (even/odd seeds) instead of first-half fitted: still held out, uses every seed.
  E C from 64 step-1-only seeds per cell; its error enters the seeds-needed formula as a floor.
- Toy scale (bigram source, 100 steps, CPU): factors are design-relevant, absolute n are not GPU-scale numbers.
- Side observation (not preregistered): engine lr* drifts -0.68 +- 0.05 octave from w64 to w512 at 100 steps.
