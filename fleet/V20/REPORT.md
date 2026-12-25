# F200-V20 report: SGD MLP width transfer, planted lr-exponent error, power table

**Verdict: NEGATIVE** (by PREREG.md's outcome rule: P1 and P2 fail on data as registered). The failure is the
registered *statistic* (the argmin "optimum" of a plateau-then-cliff loss curve), not the plant's arithmetic.

Master bbf02df, verified core built (`tools/build_core.py`; without it the SGD derivation is refused). Shipped path
only: `trace → derive_for(SGD) → parameterize → apply_multipliers / init_ / param_groups → EngineOptimizer`. Derived
rules (MSE, mean reduction): lr n / 1 / n⁻¹ and init 1 / n^-½ / n⁻¹ for fc1 / fc2 / head. 1,800 runs
(`runs.csv`): 6 widths × 4 arms × 5 seeds, 64 steps, batch 64. Pilot centre c = 0. `run.py` (runs), `analyze.py`
(registered analysis), `posthoc.py` (not registered).

## Findings

1. **P1 fails as stated: regret does not fall with width; it is already at the noise floor.** The lr tuned at 64
   lands on the target's grid winner at 3 of 5 widths; relative regret is within 2 s.e. of 0 everywhere
   (−0.03 … +0.13); its slope per octave is +0.013, 90% [+0.001, +0.024]. No decline is measurable; the log-log
   slope is undefined (negative mean regrets).
2. **P2 fails for δ = 1/8 and 1/2, holds for δ = 1/4, under the registered estimator.** The loss curve is flat for
   ~4 octaves below a divergence cliff, so the per-seed argmin has σ ≈ 0.52 octave, and the cell's blind search adds
   a cell-level error σ_c ≈ 0.37 octave that seeds do not average out (post-hoc: the four arms' width-64 cells are
   identically distributed, yet their means span −1.75 … −0.04).
3. **P3:** control drift +0.046 octave/octave, 95% [−0.048, +0.132]: no drift detected, weakly.
4. **Power (the deliverable).** With seed noise only (registered table), δ = 1/8 at τ = 1/12 needs S ≥ 9 seeds × 6
   widths for 0.8 power; δ = 1/4 needs 2–3 × 6 widths or 3–4 × {64, 2048}; δ = 1/2 needs 2. With the cell-level
   term (post-hoc table, the one to trust), **δ = 1/8 is undetectable at any seed count on any design within
   64–2048** (power ≤ 0.34), δ = 1/4 needs 15 seeds × 6 widths, δ = 1/2 needs 2 seeds × {64, 2048}. The registered
   table's own bootstrap column disagrees with its normal-theory column for the same reason. False alarm at δ = 0:
   0.05–0.06 (zero drift), up to 0.135 at the measured control drift.
5. **Post-hoc pointer for the demo's gate: use the divergence edge, not the argmin.** The largest stable coarse-grid
   lr is identical across all 5 seeds in 23 of 24 cells; the control's is the same at every width, and all three
   planted arms' edges are consistent with one edge e* ∈ [0.5, 0.75) shifted by exactly δ·log2(n/64). At 1-octave
   resolution it only resolves shifts ≥ 1 octave; a 1/8-octave edge bisection per width is the untested proposal.

## Deviations and limits

- P1's transferred lrs were all on the targets' grids, so the transfer phase added no runs.
- The registered power test treats σ as known and normal; the estimate is quantised at 1/4 octave where the parabola
  cannot be fitted (cliff neighbour diverged: 9–16 of 20 seeds per width were refined).
- "Tolerance τ" is read as the end-to-end shift over the design; the per-octave-slope reading is tabulated too.
- One task, one architecture, 64 steps, CPU; 5 seeds per cell; σ_c rests on 18 d.f. The plant is a common lr
  factor (an exact reparametrisation), so P2 tests the estimator, never the engine.
- Post-hoc sections were written after seeing the data.

# Registered analysis (`analyze.py runs.csv`)

## Optimum estimates (log2 base lr; mean ± s.d. over seeds; parabola-refined seeds of 5)

| δ | 64 | 128 | 256 | 512 | 1024 | 2048 |
|---|---|---|---|---|---|---|
| 0 | -0.037 ± 0.384 (4) | -0.152 ± 0.540 (3) | 0.009 ± 0.493 (3) | -0.077 ± 0.370 (4) | 0.152 ± 0.504 (2) | 0.118 ± 0.538 (3) |
| 1/8 | -1.748 ± 1.028 (1) | -0.548 ± 0.849 (2) | -0.687 ± 0.787 (3) | -1.361 ± 0.807 (1) | -0.201 ± 0.309 (2) | -0.200 ± 0.193 (3) |
| 1/4 | -0.567 ± 0.576 (3) | -0.397 ± 0.437 (3) | -0.465 ± 0.459 (4) | -0.510 ± 0.479 (2) | -1.231 ± 0.317 (2) | -1.399 ± 0.471 (3) |
| 1/2 | -0.460 ± 0.214 (5) | -0.425 ± 0.419 (3) | -0.808 ± 0.347 (3) | -1.272 ± 0.384 (2) | -1.500 ± 0.000 (0) | -2.399 ± 0.307 (4) |

Noise σ per width (pooled over arms, octaves): 64: 0.629, 128: 0.587, 256: 0.546, 512: 0.540, 1024: 0.335, 2048: 0.401

## P3 control drift

slope of the δ = 0 optimum against log2 n over 64..2048: +0.0458 octave/octave, 95% seed-bootstrap [-0.0483, +0.1324]; over 256..2048: +0.0559

## P2 planted shift (arm optimum − control optimum, octaves)

| δ | 64: measured (s.e.) / predicted | 128: measured (s.e.) / predicted | 256: measured (s.e.) / predicted | 512: measured (s.e.) / predicted | 1024: measured (s.e.) / predicted | 2048: measured (s.e.) / predicted | slope [95%] | predicted | verdict |
|---|---|---|---|---|---|---|---|---|---|
| 1/8 | -1.711 (0.491) / -0.000 | -0.395 (0.450) / -0.125 | -0.695 (0.415) / -0.250 | -1.283 (0.397) / -0.375 | -0.354 (0.265) / -0.500 | -0.319 (0.255) / -0.625 | +0.1857 [+0.0276, +0.3538] | -0.1250 | fails |
| 1/4 | -0.530 (0.310) / -0.000 | -0.245 (0.311) / -0.250 | -0.473 (0.301) / -0.500 | -0.432 (0.271) / -0.750 | -1.383 (0.266) / -1.000 | -1.518 (0.320) / -1.250 | -0.2374 [-0.3640, -0.1103] | -0.2500 | holds |
| 1/2 | -0.423 (0.197) / -0.000 | -0.273 (0.306) / -0.500 | -0.817 (0.269) / -1.000 | -1.194 (0.239) / -1.500 | -1.652 (0.226) / -2.000 | -2.518 (0.277) / -2.500 | -0.4283 [-0.5305, -0.3254] | -0.5000 | fails |

## P1 regret of the transferred lr (control arm, relative to the leave-one-seed-out grid winner)

| width | grid winner | from 64: lr, regret (s.e.) | from n/2: lr, regret (s.e.) |
|---|---|---|---|
| 128 | +0.00 | -0.25, -0.0026 (0.0045) | -0.25, -0.0026 (0.0045) |
| 256 | -0.25 | -0.25, -0.0266 (0.0266) | +0.00, -0.0052 (0.0101) |
| 512 | -0.25 | -0.25, -0.0137 (0.0137) | -0.25, -0.0137 (0.0137) |
| 1024 | +0.50 | -0.25, +0.1298 (0.0678) | -0.25, +0.1298 (0.0678) |
| 2048 | -0.25 | -0.25, -0.0181 (0.0181) | +0.50, +0.0345 (0.0451) |

from 64: linear slope of regret per octave of width +0.01255, 90% [+0.00090, +0.02446]; log-log slope undefined (a mean regret ≤ 0)

from n/2: linear slope of regret per octave of width +0.02628, 90% [+0.00342, +0.04856]; log-log slope undefined (a mean regret ≤ 0)

## Power table (τ = 1/12 octave, one-sided z = 1.645, σ pooled over the design's widths)

End-to-end reading: detect when |D̂| − z·se > τ, D̂ = b̂·log2(n_max/n_min). Cells: normal-theory power at S = 3 / 5 / 8 seeds per width; least S for power ≥ 0.8 / ≥ 0.9; seed-bootstrap detection rate of the planted arm's own estimates at S = 3 / 5 (control-arm mean subtracted per width, so the control's drift is not counted as signal).

| design | σ | δ = 0 false alarm S=5 (zero drift / measured control drift) | δ = 1/8 | δ = 1/4 | δ = 1/2 |
|---|---|---|---|---|---|
| 64–128 | 0.608 | 0.063 / 0.074 (D = -0.115) | 0.08 / 0.08 / 0.08; S ≥ None / None; boot 0.75 / 0.84 | 0.11 / 0.12 / 0.14; S ≥ 165 / 229; boot 0.05 / 0.07 | 0.21 / 0.29 / 0.39; S ≥ 27 / 37; boot 0.00 / 0.00 |
| 64–256 | 0.589 | 0.062 / 0.064 (D = +0.046) | 0.11 / 0.12 / 0.14; S ≥ 155 / 214; boot 0.56 / 0.73 | 0.22 / 0.30 / 0.41; S ≥ 25 / 35; boot 0.01 / 0.02 | 0.60 / 0.79 / 0.93; S ≥ 6 / 8; boot 0.01 / 0.04 |
| 64–512 | 0.586 | 0.062 / 0.063 (D = -0.040) | 0.15 / 0.20 / 0.26; S ≥ 50 / 70; boot 0.23 / 0.38 | 0.40 / 0.56 / 0.74; S ≥ 10 / 14; boot 0.02 / 0.02 | 0.91 / 0.99 / 1.00; S ≥ 3 / 3; boot 0.32 / 0.65 |
| 64–2048 | 0.527 | 0.058 / 0.086 (D = +0.155) | 0.35 / 0.49 / 0.66; S ≥ 12 / 17; boot 0.79 / 0.96 | 0.86 / 0.97 / 1.00; S ≥ 3 / 4; boot 0.70 / 0.88 | 1.00 / 1.00 / 1.00; S ≥ 2 / 2; boot 1.00 / 1.00 |
| 1024–2048 | 0.370 | 0.045 / 0.048 (D = -0.034) | 0.08 / 0.08 / 0.08; S ≥ 973 / 1348; boot 0.01 / 0.00 | 0.14 / 0.18 / 0.23; S ≥ 61 / 85; boot 0.08 / 0.07 | 0.40 / 0.55 / 0.73; S ≥ 10 / 14; boot 0.97 / 1.00 |
| 256–2048 | 0.479 | 0.055 / 0.071 (D = +0.110) | 0.19 / 0.25 / 0.33; S ≥ 34 / 47; boot 0.18 / 0.26 | 0.52 / 0.71 / 0.87; S ≥ 7 / 9; boot 0.81 / 0.95 | 0.98 / 1.00 / 1.00; S ≥ 2 / 2; boot 1.00 / 1.00 |
| 64–256–1024 | 0.518 | 0.058 / 0.100 (D = +0.189) | 0.26 / 0.35 / 0.49; S ≥ 20 / 27; boot 0.84 / 0.96 | 0.70 / 0.88 / 0.97; S ≥ 4 / 6; boot 0.55 / 0.80 | 1.00 / 1.00 / 1.00; S ≥ 2 / 2; boot 1.00 / 1.00 |
| 512–1024–2048 | 0.434 | 0.051 / 0.112 (D = +0.196) | 0.12 / 0.15 / 0.19; S ≥ 84 / 116; boot 0.63 / 0.94 | 0.32 / 0.45 / 0.61; S ≥ 14 / 19; boot 0.85 / 0.98 | 0.83 / 0.96 / 1.00; S ≥ 3 / 4; boot 1.00 / 1.00 |
| 256–512–1024–2048 | 0.464 | 0.052 / 0.095 (D = +0.168) | 0.20 / 0.28 / 0.37; S ≥ 29 / 40; boot 0.41 / 0.57 | 0.58 / 0.77 / 0.92; S ≥ 6 / 8; boot 0.96 / 1.00 | 0.99 / 1.00 / 1.00; S ≥ 2 / 2; boot 1.00 / 1.00 |
| 64–128–256–512–1024–2048 | 0.517 | 0.052 / 0.135 (D = +0.229) | 0.45 / 0.62 / 0.80; S ≥ 9 / 12; boot 0.70 / 0.87 | 0.95 / 1.00 / 1.00; S ≥ 2 / 3; boot 0.96 / 1.00 | 1.00 / 1.00 / 1.00; S ≥ 2 / 2; boot 1.00 / 1.00 |

Per-octave-slope reading (detect when |b̂| − z·se_b > τ): power at S = 3 / 5 / 8; least S for ≥ 0.8 / ≥ 0.9.

| design | δ = 1/8 | δ = 1/4 | δ = 1/2 |
|---|---|---|---|
| 64–128 | 0.08 / 0.08 / 0.08; S ≥ None / None | 0.11 / 0.12 / 0.14; S ≥ 165 / 229 | 0.21 / 0.29 / 0.39; S ≥ 27 / 37 |
| 64–256 | 0.08 / 0.08 / 0.09; S ≥ 618 / 856 | 0.17 / 0.23 / 0.30; S ≥ 39 / 54 | 0.54 / 0.72 / 0.88; S ≥ 7 / 9 |
| 64–512 | 0.08 / 0.10 / 0.11; S ≥ 272 / 377 | 0.27 / 0.38 / 0.52; S ≥ 17 / 24 | 0.83 / 0.96 / 1.00; S ≥ 3 / 4 |
| 64–2048 | 0.12 / 0.15 / 0.20; S ≥ 80 / 110 | 0.61 / 0.80 / 0.94; S ≥ 5 / 7 | 1.00 / 1.00 / 1.00; S ≥ 2 / 2 |
| 1024–2048 | 0.08 / 0.08 / 0.08; S ≥ 973 / 1348 | 0.14 / 0.18 / 0.23; S ≥ 61 / 85 | 0.40 / 0.55 / 0.73; S ≥ 10 / 14 |
| 256–2048 | 0.09 / 0.11 / 0.13; S ≥ 182 / 252 | 0.36 / 0.50 / 0.67; S ≥ 12 / 16 | 0.94 / 0.99 / 1.00; S ≥ 2 / 3 |
| 64–256–1024 | 0.11 / 0.13 / 0.16; S ≥ 120 / 166 | 0.47 / 0.65 / 0.82; S ≥ 8 / 11 | 0.99 / 1.00 / 1.00; S ≥ 2 / 2 |
| 512–1024–2048 | 0.08 / 0.09 / 0.10; S ≥ 335 / 464 | 0.24 / 0.33 / 0.46; S ≥ 21 / 29 | 0.76 / 0.92 / 0.99; S ≥ 4 / 5 |
| 256–512–1024–2048 | 0.10 / 0.12 / 0.14; S ≥ 154 / 213 | 0.40 / 0.56 / 0.73; S ≥ 10 / 14 | 0.97 / 1.00 / 1.00; S ≥ 2 / 3 |
| 64–128–256–512–1024–2048 | 0.14 / 0.19 / 0.24; S ≥ 55 / 76 | 0.76 / 0.91 / 0.99; S ≥ 4 / 5 | 1.00 / 1.00 / 1.00; S ≥ 2 / 2 |

# Post-hoc (`posthoc.py runs.csv`)

| width | s.d. of the 4 arms' aligned cell means | expected from seeds alone (σ/√5) |
|---|---|---|
| 64 | 0.733 | 0.281 |
| 128 | 0.203 | 0.263 |
| 256 | 0.270 | 0.244 |
| 512 | 0.577 | 0.241 |
| 1024 | 0.309 | 0.150 |
| 2048 | 0.235 | 0.179 |

pooled: seed σ = 0.517, cell-level σ_c = 0.369 octaves (18 d.f.; does not shrink with seeds)

| design | δ = 1/8: power S=3 / 5 / 8 / ∞; least S for 0.8 | δ = 1/4: power S=3 / 5 / 8 / ∞; least S for 0.8 | δ = 1/2: power S=3 / 5 / 8 / ∞; least S for 0.8 |
|---|---|---|---|
| 64–128 | 0.08 / 0.08 / 0.08 / 0.08; unreachable | 0.10 / 0.10 / 0.10 / 0.10; unreachable | 0.16 / 0.17 / 0.18 / 0.20; unreachable |
| 64–256 | 0.10 / 0.10 / 0.10 / 0.10; unreachable | 0.16 / 0.17 / 0.18 / 0.20; unreachable | 0.39 / 0.44 / 0.47 / 0.55; unreachable |
| 64–512 | 0.12 / 0.13 / 0.13 / 0.14; unreachable | 0.26 / 0.29 / 0.31 / 0.36; unreachable | 0.68 / 0.74 / 0.79 / 0.86; 11 |
| 64–2048 | 0.20 / 0.22 / 0.24 / 0.27; unreachable | 0.54 / 0.60 / 0.64 / 0.72; unreachable | 0.97 / 0.99 / 0.99 / 1.00; 2 |
| 1024–2048 | 0.08 / 0.08 / 0.08 / 0.08; unreachable | 0.10 / 0.10 / 0.10 / 0.10; unreachable | 0.16 / 0.17 / 0.18 / 0.20; unreachable |
| 256–2048 | 0.12 / 0.13 / 0.13 / 0.14; unreachable | 0.26 / 0.29 / 0.31 / 0.36; unreachable | 0.68 / 0.74 / 0.79 / 0.86; 11 |
| 64–256–1024 | 0.16 / 0.17 / 0.18 / 0.20; unreachable | 0.39 / 0.44 / 0.47 / 0.55; unreachable | 0.89 / 0.93 / 0.95 / 0.98; 2 |
| 512–1024–2048 | 0.10 / 0.10 / 0.10 / 0.10; unreachable | 0.16 / 0.17 / 0.18 / 0.20; unreachable | 0.39 / 0.44 / 0.47 / 0.55; unreachable |
| 256–512–1024–2048 | 0.13 / 0.13 / 0.14 / 0.15; unreachable | 0.28 / 0.31 / 0.33 / 0.38; unreachable | 0.72 / 0.78 / 0.82 / 0.89; 7 |
| 64–128–256–512–1024–2048 | 0.25 / 0.27 / 0.29 / 0.34; unreachable | 0.66 / 0.73 / 0.77 / 0.84; 15 | 1.00 / 1.00 / 1.00 / 1.00; 2 |

Divergence edge (largest coarse-grid log2 lr, step 1 octave, with a finite final loss; seed mean):

| δ | 64 | 128 | 256 | 512 | 1024 | 2048 | slope | predicted |
|---|---|---|---|---|---|---|---|---|
| 0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +0.000 | -0.000 |
| 1/8 | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | -0.2 | -0.029 | -0.125 |
| 1/4 | +0.0 | +0.0 | +0.0 | -1.0 | -1.0 | -1.0 | -0.257 | -0.250 |
| 1/2 | +0.0 | +0.0 | -1.0 | -1.0 | -2.0 | -2.0 | -0.457 | -0.500 |
