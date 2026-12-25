# F200-V09 report: H-SEP (gamma_D = -rho/(1+rho) on a separable class)

F200-V09 | NEGATIVE | pre-registered verdict fails on linear regression (edge-slice C1, SGD C2); holds post hoc on
well-populated horizons; transformer fails as predicted

Base master bbf02df. Protocol and thresholds: `PREREG.md` (committed before the main seeds). Three seeds (0, 1, 2),
CRN across lr; seed 99 only calibrated grid ranges. Runs: `hsep_run.py`; analysis: `hsep_analyze.py`; table: `show.py`.

## Pre-registered result (seed mean; SE over seeds)

| task / optimizer | verdict | gamma_meas | gamma_pred | pi | sigma | ratio meas : pred | NL at horizons |
|---|---|---|---|---|---|---|---|
| linreg / SGD | FAILS (C1, C2) | -0.402 ± 0.011 | -0.477 | 0.774 | 0.138 | 1.56 : 1.47 | 0.29, 3.12 |
| linreg / Adam | FAILS (C1) | -0.625 ± 0.001 | -0.645 | 1.468 | 0.351 | 0.86 : 0.92 | 0.36, 0.02 |
| transformer / SGD | FAILS (C1, C3) | +0.20 ± 0.52 (3 optima) | -0.532 | 0.895 | 0.243 | 0.56 : 1.39 | 0.08, 0.32 |
| transformer / Adam | FAILS (C1, C2, C3) | +0.039 ± 0.015 | -0.477 | 0.757 | 0.156 | 5.25 : 1.53 | 0.41, 0.22 |

By the pre-registered rule the headline is NEGATIVE: (a) was predicted to hold and did not pass.

## Why (a) failed, and the exploratory re-analysis (post hoc, not pre-registered)

The pre-registered horizons are the outermost slices bracketing T*, which sit at the edge of the grid with 4-5
lr points; the quadratic-fit NL statistic is unstable there (SGD: NL 3.12 on 4 points). Every interior slice is
linear: NL 0.01-0.15 (SGD, T = 8-131), 0.003-0.06 (Adam, T = 3.3-18.5). The SGD C2 miss (0.075 against a 0.05
band) comes from the same edge slice (its intercept inflates pi). This is a flaw in my horizon rule, not evidence
against H-SEP, but it is what was registered.

Post hoc, horizons = outermost slices with >= 6 points (`--min-points 6`), everything else unchanged:

| task / optimizer | verdict | gamma_meas | gamma_pred | pi | sigma | ratio meas : pred | NL |
|---|---|---|---|---|---|---|---|
| linreg / SGD | HOLDS | -0.402 ± 0.011 | -0.432 | 0.695 | 0.066 | 1.56 : 1.53 | 0.11, 0.10 |
| linreg / Adam | HOLDS | -0.625 ± 0.001 | -0.634 | 1.443 | 0.292 | 0.86 : 0.90 | 0.06, 0.003 |
| transformer / SGD | FAILS (C3) | +0.20 ± 0.52 | -0.547 | 0.673 | 0.533 | 0.56 : 2.28 | 0.09, 0.16 |
| transformer / Adam | FAILS (C1: intercept a <= 0) | +0.039 | n/a | n/a | n/a | n/a | n/a |

Caveats on the post-hoc pass: SGD's gamma gap (0.030) is inside the 0.05 band but is 2.7 seed SE, and per-seed
gamma_pred ranges -0.38 to -0.49 (sigma is poorly determined per seed); Adam's gap (0.009) exceeds 2 SE too and
passes only through the 0.05 floor. The ratio check agrees within 2% (SGD) and 5% (Adam). pi drifts with T (the
range T = 2-185 is pre-asymptotic for lambda = i^-1.5), so the two-horizon exponents are averages of local slopes.

## (b) transformer: fails as predicted

Risk sits on a plateau (~0.63-0.70 nats) then drops: the fixed-T intercept a(T) is not a power law (Adam: 0.69 at
T = 0.18, 0.62 at T = 1.4, 0.07 at T = 5.8, <= 0 at T = 8.2). Adam's eta*(D) is non-monotone: flat ~0.0035 for
D = 64-256, jumps to 0.0088 at D = 512, then falls with local slope about -0.5 for D >= 512; the single-exponent fit
gives +0.04 against a predicted -0.48, and bias:thermal is 5.3 against 1.5. SGD has only 3 interior optima
(the best lr sits one or two grid points below divergence, lr >= 3.2 diverges), so its failure is partly "no
separable interior balance on the grid", not a measured exponent.

## Deviations from PREREG

- Transformer: 2 data-stream replicas per seed (registered 4) and D <= 4096, for compute (6 ms/step on 4 cores).
- NL uses the quadratic fit's linear coefficient as b (the registration left the fit unspecified).
- Grid ranges after seed-99 calibration: linreg s2 = 4, D = 64..16384, SGD lr 0.002..0.26, Adam 2e-4..0.051;
  transformer D = 64..4096, SGD lr 0.1..6.4, Adam 5e-4..0.032 (`CONFIG` in `hsep_run.py`).
- The `--min-points` analysis is post hoc.
- Raw grids are not committed (repo rule: generated results stay out of the tree); regenerate with
  `python hsep_run.py --task T --opt O --out results/T_O.json` then `python hsep_analyze.py results/*.json`.

## Not done

A re-registered confirmation of (a) with the dense-horizon rule on fresh seeds; a longer-T linreg run in the
asymptotic power-law range; a transformer run past the plateau only (D >= 512), where eta* does fall with D.
