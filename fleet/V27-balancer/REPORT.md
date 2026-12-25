# F200-V27 re-run with the MoE balancer

Verdict: **the balancer works but not within V27's 200 steps.** With the published bias update (speed 0.001) and
sequence balance loss (weight 1e-4) on, 6/6 seed-layers still fail V27's preregistered rule at 200 steps at both widths:
the bias can travel at most 0.2 in 200 steps, less than the score gaps it must close. Run to 1000 steps (not
preregistered), 11 of 12 seed-layers' last-50 median max/mean is 1.06-1.09 against the null's q99 of 1.088 (one: 1.15)
and every expert's mean share is within 5% of B·a/N.

Setup: PREREG.md. Raw output `out/*.json(.gz)`, statistics `out/analysis.txt` (`python fleet/V27-balancer/analyze.py
out/FILE out/uniform.json`). Control (uniform routing, V27's): max/mean median 1.035, q99 1.088. Seeds 0/1/2.

## 200 steps (preregistered): median max/mean over all steps (over the last 50)

| | balancer on | balancer off |
|---|---|---|
| width 64 encoder | 1.33 / 1.20 / 1.18 (1.19 / 1.08 / 1.07) | 1.46 / 1.39 / 1.35 (1.42 / 1.36 / 1.36) |
| width 64 decoder | 1.63 / 1.31 / 1.47 (1.52 / 1.11 / 1.28) | 1.74 / 1.88 / 1.66 (1.73 / 1.88 / 1.71) |
| width 256 encoder | 1.13 / 1.21 / 1.30 (1.08 / 1.10 / 1.17) | 1.13 / 1.51 / 1.40 (1.09 / 1.49 / 1.36) |
| width 256 decoder | 1.81 / 1.96 / 1.83 (1.76 / 1.93 / 1.78) | 1.86 / 1.99 / 1.87 (1.91 / 1.99 / 1.84) |

- Balancer off at width 64 reproduces V27's numbers exactly.
- Worst expert's mean share over the last 50 steps, on: width 64 encoder 0.72 / 0.95 / 0.99, decoder 0.69 / 0.89 / 0.77;
  width 256 encoder 0.98 / 0.89 / 0.92, decoder 0.27 / 0.20 / 0.21 (off: 0.09 / 0.16 / 0.03).
- All 12 on seed-layers FAIL the rule (whole-run median max/mean above the null's q99); 3 of 12 have a last-50 median
  within it. The width-256 decoder's biases end at ±0.19-0.20, the 200-step travel limit: the update is rate-limited.
- The balance loss stays at 2.0e-4 to 2.5e-4 (its balanced value is the weight times 2 MoEs = 2e-4): at this weight it
  is no visible force here; the bias update does the balancing.
- The trainer's logged spread (`exposure_max_over_mean`, `exposure_worst_share`) equals the independently counted one
  at every step.

## 1000 steps (not preregistered; the lr schedule spans the 1000 steps)

| | last-50 median max/mean | worst single-step share, last 50 | first step whose 50-step median is within q99 |
|---|---|---|---|
| width 64 encoder | 1.08 / 1.08 / 1.06 | 0.81 / 0.79 / 0.84 | 148 / 126 / 138 |
| width 64 decoder | 1.08 / 1.07 / 1.08 | 0.81 / 0.77 / 0.76 | 588 / 321 / 577 |
| width 256 encoder | 1.09 / 1.09 / 1.08 | 0.77 / 0.75 / 0.75 | 235 / 533 / 431 |
| width 256 decoder | 1.09 / 1.09 / 1.15 | 0.80 / 0.76 / 0.68 | 640 / 884 / 708 |

- Every expert's mean share over the last 50 steps is in [0.97, 1.03] (width 64) and [0.96, 1.05] (width 256).
- Single steps stay wider than the Binomial null (null's least share 0.86): the constant sign step dithers. Balance is
  established on the window mean, at the null's edge per step.
- Time to balance grew with width (decoder: ~320-590 steps at 64, ~640-880 at 256): larger score gaps at a fixed speed.

## Top-k boundary ties (k-th and (k+1)-th selection score equal; mean share of tokens per step)

- fp32 as run: 0 (one token in all runs).
- Router scores under BF16 autocast, no bias (what an unbalanced BF16 run selects on): 0.7-1.0% at width 64, 0.2-0.6% at
  width 256.
- BF16 scores plus the fp32 bias (what the balanced trainer selects on): 0.004-0.08%; the remainder is where two
  experts' biases coincide.
- Limits: scores recomputed under CPU BF16 autocast from fp32 inputs, not a BF16 GPU forward; DeepSeek's sqrt-softplus
  scores only (Kimi's sigmoid is not in the release trainer and was not measured).

## Limits

V27's: CPU fp32, smallest replica (depth 1, N = 4, k = 2), byte text, default init, one lr. The 1000-step result is
post hoc. Not run: larger N, the release shards, DDP (the loads are all-reduced before the update; untested here).
