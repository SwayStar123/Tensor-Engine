# F200-V01 report: sweep-free step-level check of the sign-action law on the dense Llama replica

Verdict: **DONE, viable at step one; not viable as an absolute check past step one.** Predictions frozen in
`PREREG.md` (commit before any run). Scripts: `step_check.py` (runs), `analyze.py` (tables). Master bbf02df, verified
core built, CPU, float64. 4 widths x 3 seeds x 29 matrices x 3 steps, clean and planted; one lr (2^-10), no sweep.
Raw JSON is under `results/V01/` (gitignored); the tables below are `analyze.py`'s output.

## Against the frozen predictions
1. **Step 1: holds.** Every class: |level| <= 0.076 octaves (worst w2, -0.076; next wo, +0.023; the rest <= 0.008),
   residual slope |b| <= 0.011 (band 0.06), SE <= 0.006. No side dependence: rho before vs after the meeting differs by
   <= 0.002 (wq, wk, wv, w1, w3, out straddle h = 100..135; wo (P_eff 14..22) and w2 (fan-in 11w/4) lie wholly after).
   Measured slopes 0.80..0.89 equal the law's to 0.01, so the asymptotic slope 1 would miss by 0.11..0.20. No
   `from_kernels` refusal (0/1044).
2. **Steps 8, 32: the law misses in level, as predicted.** rho = -1.3..-1.7 (step 8), -1.8..-2.6 (step 32). Most is
   the per-unit-lr update RMS (log2 -1.2..-2.25, momentum over fresh batches); the rest (-0.1..-0.4) is lost
   coherence. Residual slope -0.02..-0.07 for six classes, -0.17/-0.21 for wo, -0.07/-0.11 for out: not a usable
   absolute band. The engine already states the law advisory past step one; this measures by how much.
3. **Plant (w1 lr exponent +1/4): detected.** Step 1: b(w1) = +0.249 +- 0.001 vs clean -0.001 +- 0.001; every other
   class moves by 0.000. Steps 8, 32: plant - clean = +0.250, +0.247 (SE 0.004, 0.008), others <= 0.005: a
   differential (plant vs clean run) check works at every step; the absolute one only at step 1.
   Caveat: the statistic divides by the engine's lr, so at step 1 it sees an executed-vs-rule lr mismatch and a wrong
   law slope; it says nothing about the lr exponent being optimal (`FIRST_STEP_SIGN_LAW` says the same).
4. **Control: holds, with one sign error of mine.** Gaussian inputs at the population P = T: b = -0.003 +- 0.006.
   Uncorrected plug-in P: a finite-size slope of the predicted size, b = **+0.053** +- 0.004 (I predicted <= -0.05:
   the over-prediction is largest at small n, so rho rises with n; wrong sign in the prereg, same effect), removed by
   `coordinates=n` (b = -0.001). Haar-orthogonal inputs (Gram exactly I): b = +0.0002 +- 0.0001 against the
   Gram-conditional form, i.e. no finite-size slope.

## Note for the lead (not acted on)
For Gram-fixed inputs the law declared at the population P_eff = T over-predicts before the meeting: rho = -0.35 at
n = T, slope +0.091. The own term is (1 - 2/pi) of the Gaussian one (the Gaussian law's own term includes the sample
Gram's fluctuation, amplified coherently), so the terms meet near (pi/2 - 1) T, not (pi/2) T. `from_kernels(...,
coordinates=n)` reproduces the Gram-fixed form exactly but refuses at n = T (corrected 1/P_eff = 0; 2 of 3 seeds).
A declared P_eff for inputs whose Gram does not fluctuate (one-hot, orthogonal, lookup of distinct ids) is the case to
check against `SIGN_LAW`'s "independent across coordinates" premise.

## Limits
One model, one data law (a synthetic Markov chain), one lr, batch 8 x 16, weight decay 0, 32 steps; classes are named
by module suffix. The step-8/32 statements are measurements, not engine predictions.


## Clean

| class | step | level | resid slope b +- SE | meas slope | law slope | rho before | rho after | n(before/after) | refused | P_eff 64..512 | u max | log2 update RMS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wq | 1 | +0.003 | +0.000 +- 0.001 | 0.803 | 0.803 | +0.002 | +0.004 | 12/36 | 0/48 | 76/77/75/73 | 1.5e-03 | -0.00 |
| wq | 8 | -1.570 | -0.051 +- 0.002 | 0.733 | 0.785 | -1.516 | -1.608 | 20/28 | 0/48 | 87/85/88/89 | 1.4e-03 | -1.44 |
| wq | 32 | -2.408 | -0.062 +- 0.011 | 0.733 | 0.795 | -2.324 | -2.447 | 15/33 | 0/48 | 80/80/80/80 | 1.1e-03 | -2.25 |
| wk | 1 | +0.004 | -0.001 +- 0.001 | 0.801 | 0.802 | +0.004 | +0.004 | 15/33 | 0/48 | 71/78/77/76 | 8.0e-04 | -0.00 |
| wk | 8 | -1.573 | -0.043 +- 0.006 | 0.737 | 0.780 | -1.528 | -1.606 | 20/28 | 0/48 | 86/86/89/87 | 7.1e-04 | -1.44 |
| wk | 32 | -2.417 | -0.070 +- 0.006 | 0.724 | 0.794 | -2.317 | -2.463 | 15/33 | 0/48 | 77/78/81/80 | 5.5e-04 | -2.25 |
| wv | 1 | +0.002 | -0.000 +- 0.003 | 0.811 | 0.811 | +0.001 | +0.002 | 15/33 | 0/48 | 65/74/74/75 | 4.8e-04 | -0.00 |
| wv | 8 | -1.584 | -0.054 +- 0.007 | 0.719 | 0.774 | -1.515 | -1.626 | 18/30 | 0/48 | 74/82/85/86 | 4.3e-04 | -1.43 |
| wv | 32 | -2.417 | -0.062 +- 0.003 | 0.735 | 0.797 | -2.316 | -2.455 | 13/35 | 0/48 | 69/70/72/76 | 3.4e-04 | -2.22 |
| wo | 1 | +0.023 | -0.011 +- 0.002 | 0.818 | 0.828 | +nan | +0.023 | 0/48 | 0/48 | 14/18/21/22 | 9.5e-04 | -0.00 |
| wo | 8 | -1.730 | -0.168 +- 0.012 | 0.609 | 0.778 | +nan | -1.730 | 0/48 | 0/48 | 13/19/22/25 | 8.5e-04 | -1.43 |
| wo | 32 | -2.594 | -0.213 +- 0.015 | 0.631 | 0.843 | +nan | -2.594 | 0/48 | 0/48 | 14/18/21/22 | 6.6e-04 | -2.22 |
| w1 | 1 | +0.008 | -0.001 +- 0.001 | 0.807 | 0.808 | +0.009 | +0.007 | 12/36 | 0/48 | 73/72/70/71 | 2.7e-03 | -0.00 |
| w1 | 8 | -1.327 | -0.042 +- 0.004 | 0.740 | 0.782 | -1.285 | -1.358 | 20/28 | 0/48 | 82/84/86/87 | 2.4e-03 | -1.21 |
| w1 | 32 | -1.789 | -0.046 +- 0.008 | 0.748 | 0.794 | -1.713 | -1.815 | 12/36 | 0/48 | 74/77/77/77 | 1.9e-03 | -1.65 |
| w3 | 1 | +0.008 | -0.001 +- 0.001 | 0.806 | 0.807 | +0.009 | +0.007 | 12/36 | 0/48 | 70/73/71/71 | 2.8e-03 | -0.00 |
| w3 | 8 | -1.328 | -0.041 +- 0.004 | 0.743 | 0.783 | -1.285 | -1.359 | 20/28 | 0/48 | 83/85/86/87 | 2.6e-03 | -1.21 |
| w3 | 32 | -1.793 | -0.042 +- 0.010 | 0.751 | 0.794 | -1.727 | -1.815 | 12/36 | 0/48 | 75/78/78/78 | 2.0e-03 | -1.66 |
| w2 | 1 | -0.076 | +0.007 +- 0.001 | 0.888 | 0.881 | +nan | -0.076 | 0/48 | 0/48 | 64/70/69/71 | 1.7e-03 | -0.00 |
| w2 | 8 | -1.445 | -0.027 +- 0.005 | 0.832 | 0.859 | +nan | -1.445 | 0/48 | 0/48 | 73/82/87/87 | 1.5e-03 | -1.21 |
| w2 | 32 | -1.878 | -0.019 +- 0.008 | 0.844 | 0.863 | +nan | -1.878 | 0/48 | 0/48 | 66/75/75/77 | 1.2e-03 | -1.66 |
| out | 1 | +0.006 | +0.001 +- 0.006 | 0.826 | 0.826 | +0.005 | +0.006 | 1/11 | 0/12 | 41/52/51/52 | 5.6e-05 | -0.00 |
| out | 8 | -1.568 | -0.072 +- 0.017 | 0.687 | 0.760 | -1.482 | -1.576 | 1/11 | 0/12 | 37/58/64/68 | 5.1e-05 | -1.24 |
| out | 32 | -2.291 | -0.110 +- 0.010 | 0.713 | 0.822 | -2.092 | -2.331 | 2/10 | 0/12 | 42/47/46/49 | 4.0e-05 | -1.82 |

## Plant: w1 lr exponent + 1/4

| class | step | level | resid slope b +- SE | meas slope | law slope | rho before | rho after | n(before/after) | refused | P_eff 64..512 | u max | log2 update RMS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| wq | 1 | +0.003 | +0.000 +- 0.001 | 0.803 | 0.803 | +0.002 | +0.004 | 12/36 | 0/48 | 76/77/75/73 | 1.5e-03 | -0.00 |
| wq | 8 | -1.570 | -0.052 +- 0.002 | 0.733 | 0.785 | -1.516 | -1.608 | 20/28 | 0/48 | 87/85/88/89 | 1.4e-03 | -1.44 |
| wq | 32 | -2.412 | -0.065 +- 0.010 | 0.730 | 0.795 | -2.324 | -2.452 | 15/33 | 0/48 | 80/80/80/80 | 1.1e-03 | -2.26 |
| wk | 1 | +0.004 | -0.001 +- 0.001 | 0.801 | 0.802 | +0.004 | +0.004 | 15/33 | 0/48 | 71/78/77/76 | 8.0e-04 | -0.00 |
| wk | 8 | -1.574 | -0.043 +- 0.006 | 0.737 | 0.780 | -1.528 | -1.606 | 20/28 | 0/48 | 86/86/89/87 | 7.1e-04 | -1.44 |
| wk | 32 | -2.421 | -0.073 +- 0.005 | 0.721 | 0.794 | -2.318 | -2.468 | 15/33 | 0/48 | 77/78/81/80 | 5.5e-04 | -2.26 |
| wv | 1 | +0.002 | -0.000 +- 0.003 | 0.811 | 0.811 | +0.001 | +0.002 | 15/33 | 0/48 | 65/74/74/75 | 4.8e-04 | -0.00 |
| wv | 8 | -1.585 | -0.055 +- 0.007 | 0.719 | 0.774 | -1.515 | -1.627 | 18/30 | 0/48 | 74/82/85/86 | 4.3e-04 | -1.43 |
| wv | 32 | -2.421 | -0.065 +- 0.004 | 0.731 | 0.797 | -2.316 | -2.460 | 13/35 | 0/48 | 69/70/72/76 | 3.4e-04 | -2.22 |
| wo | 1 | +0.023 | -0.011 +- 0.002 | 0.818 | 0.828 | +nan | +0.023 | 0/48 | 0/48 | 14/18/21/22 | 9.5e-04 | -0.00 |
| wo | 8 | -1.730 | -0.169 +- 0.012 | 0.609 | 0.778 | +nan | -1.730 | 0/48 | 0/48 | 13/19/22/25 | 8.5e-04 | -1.43 |
| wo | 32 | -2.597 | -0.215 +- 0.014 | 0.628 | 0.843 | +nan | -2.597 | 0/48 | 0/48 | 14/18/21/22 | 6.6e-04 | -2.22 |
| w1 | 1 | +0.383 | +0.249 +- 0.001 | 1.057 | 0.808 | +0.009 | +0.507 | 12/36 | 0/48 | 73/72/70/71 | 2.7e-03 | +0.37 |
| w1 | 8 | -0.953 | +0.208 +- 0.004 | 0.990 | 0.782 | -1.185 | -0.787 | 20/28 | 0/48 | 82/84/86/87 | 2.4e-03 | -0.84 |
| w1 | 32 | -1.419 | +0.200 +- 0.008 | 0.994 | 0.794 | -1.713 | -1.321 | 12/36 | 0/48 | 74/77/77/78 | 1.9e-03 | -1.28 |
| w3 | 1 | +0.008 | -0.001 +- 0.001 | 0.806 | 0.807 | +0.009 | +0.007 | 12/36 | 0/48 | 70/73/71/71 | 2.8e-03 | -0.00 |
| w3 | 8 | -1.328 | -0.041 +- 0.004 | 0.742 | 0.783 | -1.285 | -1.359 | 20/28 | 0/48 | 83/85/86/87 | 2.6e-03 | -1.21 |
| w3 | 32 | -1.794 | -0.043 +- 0.009 | 0.750 | 0.793 | -1.727 | -1.817 | 12/36 | 0/48 | 75/78/78/78 | 2.0e-03 | -1.66 |
| w2 | 1 | -0.076 | +0.007 +- 0.001 | 0.888 | 0.881 | +nan | -0.076 | 0/48 | 0/48 | 64/70/69/71 | 1.7e-03 | -0.00 |
| w2 | 8 | -1.444 | -0.026 +- 0.005 | 0.835 | 0.861 | +nan | -1.444 | 0/48 | 0/48 | 73/82/87/86 | 1.5e-03 | -1.21 |
| w2 | 32 | -1.871 | -0.014 +- 0.008 | 0.873 | 0.886 | +nan | -1.871 | 0/48 | 0/48 | 66/74/74/76 | 1.2e-03 | -1.66 |
| out | 1 | +0.006 | +0.001 +- 0.006 | 0.826 | 0.826 | +0.005 | +0.006 | 1/11 | 0/12 | 41/52/51/52 | 5.6e-05 | -0.00 |
| out | 8 | -1.568 | -0.072 +- 0.017 | 0.687 | 0.760 | -1.482 | -1.576 | 1/11 | 0/12 | 37/58/64/68 | 5.1e-05 | -1.24 |
| out | 32 | -2.292 | -0.111 +- 0.010 | 0.712 | 0.823 | -2.092 | -2.332 | 2/10 | 0/12 | 42/47/46/49 | 4.0e-05 | -1.83 |

## Plant minus clean (residual slope b)

| class | step | delta b | clean SE | plant SE |
|---|---|---|---|---|
| wq | 1 | +0.000 | 0.001 | 0.001 |
| wq | 8 | -0.000 | 0.002 | 0.002 |
| wq | 32 | -0.003 | 0.011 | 0.010 |
| wk | 1 | +0.000 | 0.001 | 0.001 |
| wk | 8 | -0.000 | 0.006 | 0.006 |
| wk | 32 | -0.003 | 0.006 | 0.005 |
| wv | 1 | +0.000 | 0.003 | 0.003 |
| wv | 8 | -0.000 | 0.007 | 0.007 |
| wv | 32 | -0.003 | 0.003 | 0.004 |
| wo | 1 | +0.000 | 0.002 | 0.002 |
| wo | 8 | -0.000 | 0.012 | 0.012 |
| wo | 32 | -0.003 | 0.015 | 0.014 |
| w1 | 1 | +0.250 | 0.001 | 0.001 |
| w1 | 8 | +0.250 | 0.004 | 0.004 |
| w1 | 32 | +0.247 | 0.008 | 0.008 |
| w3 | 1 | +0.000 | 0.001 | 0.001 |
| w3 | 8 | -0.000 | 0.004 | 0.004 |
| w3 | 32 | -0.001 | 0.010 | 0.009 |
| w2 | 1 | +0.000 | 0.001 | 0.001 |
| w2 | 8 | +0.001 | 0.005 | 0.005 |
| w2 | 32 | +0.005 | 0.008 | 0.008 |
| out | 1 | +0.000 | 0.006 | 0.006 |
| out | 8 | -0.000 | 0.017 | 0.017 |
| out | 32 | -0.001 | 0.010 | 0.010 |

## Control (T = 64, meeting 99.5)

| inputs | law | b +- SE | rho at n = 64, 128, 256, 512 |
|---|---|---|---|
| gaussian | population | -0.0032 +- 0.0057 | -0.000, +0.005, -0.007, -0.007 |
| gaussian | plug | +0.0529 +- 0.0041 | -0.235, -0.175, -0.121, -0.076 |
| gaussian | corrected | -0.0008 +- 0.0035 | -0.004, -0.001, -0.004, -0.006 |
| gaussian | gram_fixed | -0.0941 +- 0.0057 | +0.351, +0.240, +0.135, +0.072 |
| orthogonal | population | +0.0911 +- 0.0001 | -0.351, -0.233, -0.140, -0.078 |
| orthogonal | plug | +0.0911 +- 0.0001 | -0.351, -0.233, -0.140, -0.078 |
| orthogonal | corrected | -0.0001 +- nan | +0.000, +0.001, +0.001, +0.000 |
| orthogonal | gram_fixed | +0.0002 +- 0.0001 | +0.000, +0.002, +0.002, +0.001 |
