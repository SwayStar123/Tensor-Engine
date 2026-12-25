# F200-V31 frozen predictions (phase 1, forward only; no gain gradient executed yet)

From `predict.py` (`predictions.json`, `predict.log`). e = -1 (`eps_gradient` n^-1 for every gain; the head's
`init_std` is n^-1). rho is the linearised coherent/noise ms ratio from the init draws (seed geometric mean);
R its diagonal (Stein mean) part; R closed = P (n0 / n^2)(1 - 1/V).

| B | n | R closed | R | K | rho | r_eff |
|---|---|---|---|---|---|---|
| 2 | 16 | 1.94 | 2.27 | 0.0373 | 2.46 | 5.84 |
| 2 | 32 | 0.484 | 0.662 | 0.0556 | 0.672 | 8.3 |
| 2 | 64 | 0.121 | 0.147 | 0.113 | 0.164 | 9.79 |
| 2 | 128 | 0.0303 | 0.0371 | 0.31 | 0.0509 | 10.5 |
| 2 | 256 | 0.00757 | 0.00941 | 0.531 | 0.014 | 10.4 |
| 2 | 512 | 0.00189 | 0.00249 | 1.27 | 0.00552 | 8.89 |
| 2 | 1024 | 0.000473 | 0.0006 | 2.71 | 0.00219 | 9.57 |
| 2 | 2048 | 0.000118 | 0.000151 | 4.64 | 0.000846 | 10.7 |
| 8 | 16 | 7.75 | 9.03 | 0.0219 | 9.4 | 7.88 |
| 8 | 32 | 1.94 | 2.39 | 0.0462 | 2.38 | 12.1 |
| 8 | 64 | 0.484 | 0.543 | 0.0793 | 0.56 | 14.9 |
| 8 | 128 | 0.121 | 0.138 | 0.191 | 0.165 | 17 |
| 8 | 256 | 0.0303 | 0.0356 | 0.374 | 0.0481 | 17.3 |
| 8 | 512 | 0.00757 | 0.00911 | 0.694 | 0.0148 | 17.2 |
| 8 | 1024 | 0.00189 | 0.00221 | 1.67 | 0.00584 | 18.2 |
| 8 | 2048 | 0.000473 | 0.000563 | 2.84 | 0.00214 | 18.2 |
| 32 | 16 | 31 | 37.1 | 0.0196 | 36.1 | 8.18 |
| 32 | 32 | 7.75 | 9.66 | 0.0339 | 9.2 | 12.9 |
| 32 | 64 | 1.94 | 2.16 | 0.0594 | 2.27 | 18.4 |
| 32 | 128 | 0.484 | 0.55 | 0.168 | 0.656 | 19.8 |
| 32 | 256 | 0.121 | 0.14 | 0.299 | 0.178 | 21.9 |
| 32 | 512 | 0.0303 | 0.0355 | 0.573 | 0.0548 | 22 |
| 32 | 1024 | 0.00757 | 0.00863 | 1.26 | 0.0196 | 25.1 |
| 32 | 2048 | 0.00189 | 0.00219 | 2.26 | 0.00705 | 23.6 |

| B | n* (rho = 1) | n* closed form | slope 16-128 (O4's window) | slope 32-256 | slope 256-2048 |
|---|---|---|---|---|---|
| 2 | 25.9 | 22.3 | -1.28 | -1.12 | -1.00 |
| 8 | 48.5 | 44.5 | -1.53 | -1.27 | -1.01 |
| 32 | 101.1 | 89.1 | -1.75 | -1.52 | -1.04 |

Changes to the protocol before phase 2, none after:

- Width 16 added (O4's own fit window 16-128, `experiments/eps_onset_check.py`'s ratios 1-8); P1-P6 keep their
  preregistered widths.
- The closed-form R uses the head's rule directly: `GraphModel.predicted_rms` took > 90 s per model.
- A first draft of `predict.py` rebuilt the head from logits by least squares (rank P, wrong past n > P); it now
  reads the executed head parameter (`identity_error` checks logits = stream x head). Forward-only both times.
- P4 as numbers: n*(B=32) / n*(B=2) predicted 3.9 (closed form 4).
