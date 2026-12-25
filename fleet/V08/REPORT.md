# F200-V08 report: break-even and divergence-edge lr, MLP, sign / Adam, T = 1 and 64, widths 64-1024

Verdict by the preregistered rules (`PREREG.md`, committed before any run): **P1 not supported, P2 not supported.**
Neither is cleanly refuted either: the sign cells are underpowered. Run: `PYTHONPATH=. python fleet/V08/run.py OUT.json`
(about 7 min on 4 cores), `python fleet/V08/analyze.py OUT.json`; the analysis output is reproduced below verbatim.

Setup limits: the verified core was not built (conservative path, `CoreUnavailableWarning`); the engine's width
exponents were read from `parameterize(derive_for(graph, ADAM), ADAM)` at run time (fc1 std 0 / lr 0 / eps -1, fc2
-1/2 / -1 / -1, head -1 / -1 / 0) and applied by hand, since `init_` / `param_groups` refuse without the core.
Extra installs beyond the task's: scipy, highspy, python-flint (the engine's own requirements).

## P1: break-even lr follows 1 / (1 + h_J / n): not supported

- **P1a, fans differ by >= 2: FAIL for fc2.** Step-one action fans (main): joint 9.70, fc2 10.96, head 20.97, fc1 15.55.
  h_J is 11.3 below head's fan but only 1.27 below fc2's. Control: joint 8.22, fc2 9.62 (difference 1.39), head 24.43.
- **P1b per cell** (max deviation of log2 c* + log2(1 + h_J/n) <= 0.10 oct, and better than no law and than each
  per-read fan):
  - sign T = 1: FAIL. c* does not rise with width (OLS slope -0.05 oct per doubling); "no law" fits best.
  - sign T = 64: PASS, weakly. Max deviation 0.078 oct; but fc2's fan fits equally (rms 0.049 both) and c* moves only
    0.23 oct, about the seed spread.
  - Adam T = 64: FAIL. c* rises 1.7 oct over the widths (slope +0.47 per doubling), far more than any fan near 10
    gives (the break-even's own fitted fan is ~124).
  - Control (orthogonal inputs): all three FAIL the rule; in both sign cells the h_J form beats "no law" but not the
    per-read fans, which are within 1.4 of h_J.
- Caveats. The fans are fits over five widths of three-seed means, and the joint action itself scatters ~10% across
  widths (3602, 3038, 3393, 2989, 3162), so h_J is known only roughly and the gap h_J - h_fc2 is inside that noise.
  The control's fan-n reads did not reproduce the reference h = (pi/2) 8 - 1 = 11.57 cleanly (fc2 9.62, head 24.43),
  so the action-fan measurement itself is not validated at this seed count. The sign cells cannot separate the laws:
  a fan near 10 predicts only ~0.2 oct over 64-1024.

## P2: divergence edge rises with width in every cell: not supported

- sign T = 64 (main): edge flat, not rising: seed-mean log2 c_div -2.09 -2.06 -1.92 -1.89 -1.99, seed slopes +0.05,
  +0.10, -0.04 oct per doubling. Control the same (+0.11, +0.02, +0.02, non-monotone).
- Adam T = 64 (main): rises in every seed (slopes +0.53, +0.39, +0.38) but not monotonically (dips at 128).
  Control: flat to mixed (+0.16, -0.12, +0.30).
- sign T = 1: the 10 L_0 edge is bimodal (about 2^-3 or 2^0 from seed to seed), an artefact of the threshold on a
  one-step loss with tanh saturation; its fall with width is not read as divergence. The 100 L_0 edge rises in every
  seed there.
- What does hold: at T = 64 no cell's edge falls materially (worst seed slope -0.04 oct per doubling under sign,
  -0.12 in the Adam control). So "does not fall" is consistent with the data; "rises in every cell" is not shown.

## Raw analysis output

```

## main
step-one action fans: joint 9.70, fc1 15.55, fc2 10.96, head 20.97
A^2 joint by width: 3602, 3038, 3393, 2989, 3162
first-order decrease by width: 67.64, 55.45, 54.77, 50.64, 53.39
P1a |h_J - h_l| >= 2 for fc2, head: FAIL (differences -1.27, -11.27; ratios 0.88, 0.46)

main sign_T1
  log2 break_even by width, per seed: -5.66 -5.86 -6.36 -6.24 -6.08 | -6.07 -5.70 -5.74 -5.65 -5.93 | -5.18 -5.61 -5.51 -5.55 -5.55
  log2 edge10 by width, per seed: -0.82 -3.03 -3.76 -3.52 -3.42 | -0.71 -0.56 -3.26 -3.26 -3.63 | -0.69 +0.18 -2.86 -2.32 -2.52
  log2 edge100 by width, per seed: +0.76 +1.23 +1.34 +1.55 +2.61 | +0.23 +0.94 +1.20 +1.78 +2.83 | +0.68 +1.46 +1.74 +1.68 +3.19
  break-even moves 0.24 oct; under h_J max dev 0.266, rms 0.154; rms under none 0.088, fc1 0.191, fc2 0.162, head 0.222; descriptive: the fan the break-even itself fits is -9.75, OLS slope -0.052
  P1b: FAIL
  P2 edge10: FAIL (seed-mean -0.74 -1.14 -3.29 -3.03 -3.19; seed slopes -0.570 -0.853 -0.616)
  P2 edge100 (descriptive): PASS (seed-mean +0.56 +1.21 +1.42 +1.67 +2.88; seed slopes +0.403 +0.604 +0.524)

main sign_T64
  log2 break_even by width, per seed: -3.65 -3.50 -3.54 -3.46 -3.44 | -3.71 -3.48 -3.73 -3.49 -3.56 | -3.50 -3.34 -3.33 -3.24 -3.24
  log2 edge10 by width, per seed: -1.98 -2.13 -2.01 -1.87 -1.85 | -2.50 -2.25 -2.05 -2.03 -2.13 | -1.78 -1.81 -1.69 -1.77 -2.00
  log2 edge100 by width, per seed: -0.49 -0.37 -0.51 -0.41 -0.50 | -0.63 -0.44 -0.41 -0.44 -0.51 | -0.12 +0.00 -0.17 -0.25 -0.17
  break-even moves 0.23 oct; under h_J max dev 0.078, rms 0.049; rms under none 0.085, fc1 0.060, fc2 0.049, head 0.083; descriptive: the fan the break-even itself fits is 9.97, OLS slope +0.047
  P1b: PASS
  P2 edge10: FAIL (seed-mean -2.09 -2.06 -1.92 -1.89 -1.99; seed slopes +0.052 +0.096 -0.040)
  P2 edge100 (descriptive): FAIL (seed-mean -0.41 -0.27 -0.36 -0.37 -0.39; seed slopes -0.005 +0.024 -0.038)

main adam_T64
  log2 break_even by width, per seed: +0.52 -0.10 +0.97 +1.88 +2.00 | -1.04 -0.09 +0.47 +0.95 +1.48 | +0.76 +0.08 +0.84 +1.50 +1.56
  log2 edge10 by width, per seed: +1.18 +1.10 +1.59 +2.61 +3.06 | +1.71 +1.09 +1.38 +2.12 +3.13 | +1.95 +1.08 +2.07 +2.83 +3.00
  log2 edge100 by width, per seed: +3.12 +3.08 +3.20 +4.00 +4.22 | +3.38 +2.23 +3.00 +3.24 +4.15 | +3.17 +3.26 +3.24 +3.91 +4.36
  break-even moves 1.72 oct; under h_J max dev 0.829, rms 0.638; rms under none 0.695, fc1 0.608, fc2 0.631, head 0.582; descriptive: the fan the break-even itself fits is 123.57, OLS slope +0.469
  P1b: FAIL
  P2 edge10: FAIL (seed-mean +1.61 +1.09 +1.68 +2.52 +3.06; seed slopes +0.527 +0.386 +0.384)
  P2 edge100 (descriptive): FAIL (seed-mean +3.23 +2.85 +3.14 +3.72 +4.24; seed slopes +0.312 +0.253 +0.305)

## control
step-one action fans: joint 8.22, fc1 9.66, fc2 9.62, head 24.43
A^2 joint by width: 4186, 3980, 3878, 3878, 3638
first-order decrease by width: 123.7, 123.1, 130, 133.4, 122.9
P1a |h_J - h_l| >= 2 for fc2, head: FAIL (differences -1.39, -16.21; ratios 0.85, 0.34)

control sign_T1
  log2 break_even by width, per seed: -5.20 -4.63 -4.86 -4.60 -4.74 | -4.90 -5.02 -4.62 -4.79 -4.76 | -4.65 -4.90 -4.60 -4.53 -4.62
  log2 edge10 by width, per seed: -3.66 -0.10 -2.99 -0.02 -2.84 | -1.24 -3.08 +0.03 -2.74 -2.86 | -1.02 -3.19 -2.19 -0.13 -2.31
  log2 edge100 by width, per seed: +0.48 +1.05 +1.90 +2.65 +3.54 | +1.00 +1.01 +1.38 +3.02 +1.97 | +0.16 +0.83 +1.75 +2.54 +2.63
  break-even moves 0.27 oct; under h_J max dev 0.074, rms 0.053; rms under none 0.103, fc1 0.047, fc2 0.047, head 0.072; descriptive: the fan the break-even itself fits is 13.68, OLS slope +0.063
  P1b: FAIL
  P2 edge10: FAIL (seed-mean -1.97 -2.12 -1.72 -0.96 -2.67; seed slopes +0.173 -0.289 +0.048)
  P2 edge100 (descriptive): FAIL (seed-mean +0.55 +0.96 +1.67 +2.74 +2.72; seed slopes +0.772 +0.395 +0.666)

control sign_T64
  log2 break_even by width, per seed: -4.13 -3.50 -3.67 -3.51 -3.52 | -3.78 -3.50 -3.31 -3.37 -3.47 | -3.62 -3.66 -3.69 -3.51 -3.51
  log2 edge10 by width, per seed: -2.63 -2.16 -2.15 -2.00 -2.15 | -2.21 -2.06 -1.94 -1.98 -2.14 | -2.12 -2.12 -2.07 -2.13 -2.03
  log2 edge100 by width, per seed: -0.67 -0.54 -0.63 -0.53 -0.63 | -0.77 -0.75 -0.25 -0.25 -0.49 | -0.51 -0.44 -0.52 -0.53 -0.48
  break-even moves 0.38 oct; under h_J max dev 0.154, rms 0.080; rms under none 0.134, fc1 0.072, fc2 0.073, head 0.055; descriptive: the fan the break-even itself fits is 19.55, OLS slope +0.077
  P1b: FAIL
  P2 edge10: FAIL (seed-mean -2.32 -2.11 -2.05 -2.03 -2.11; seed slopes +0.112 +0.022 +0.017)
  P2 edge100 (descriptive): FAIL (seed-mean -0.65 -0.58 -0.47 -0.44 -0.53; seed slopes +0.008 +0.106 -0.004)

control adam_T64
  log2 break_even by width, per seed: -0.25 +0.94 +0.77 +0.41 +0.68 | +0.80 +0.86 +1.38 +1.42 +0.96 | +1.06 +0.41 +1.17 +0.88 +0.65
  log2 edge10 by width, per seed: +1.98 +2.25 +2.43 +2.83 +2.50 | +2.75 +2.32 +2.48 +2.57 +2.03 | +1.99 +1.57 +2.91 +2.54 +2.98
  log2 edge100 by width, per seed: +4.49 +4.15 +4.24 +3.71 +4.32 | +4.28 +4.61 +4.84 +4.58 +4.33 | +4.27 +4.27 +4.50 +3.98 +4.51
  break-even moves 0.57 oct; under h_J max dev 0.272, rms 0.153; rms under none 0.188, fc1 0.149, fc2 0.149, head 0.140; descriptive: the fan the break-even itself fits is 20.13, OLS slope +0.062
  P1b: FAIL
  P2 edge10: FAIL (seed-mean +2.24 +2.04 +2.61 +2.65 +2.51; seed slopes +0.161 -0.119 +0.296)
  P2 edge100 (descriptive): FAIL (seed-mean +4.35 +4.34 +4.53 +4.09 +4.39; seed slopes -0.079 +0.008 +0.019)

P1 (main cells): FAILS; P2 (main cells): FAILS
```
