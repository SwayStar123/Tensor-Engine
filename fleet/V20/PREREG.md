# F200-V20 pre-registration: SGD MLP width transfer, planted lr-exponent error, power table

Written before any training run (only a 20-step API/timing probe ran). Master bbf02df.

## Setup (fixed)

- Model: the README quickstart MLP (8 → n → n → 2, tanh, no biases), widths n ∈ {64, 128, 256, 512, 1024, 2048}.
- Rules: the shipped path, `trace(widths=(4, 8), objective=MSE)` → `derive_for(graph, SGD)` → `parameterize` →
  `apply_multipliers` / `init_` / `param_groups(base_lr, reference={"width": 64})` → `EngineOptimizer`. No rule is
  re-implemented.
- Task: fixed regression. Inputs x ~ N(0, I₈); targets from a fixed tanh teacher (8 → 16 → 2, torch seed 0);
  1024 train and 1024 test points, the same for every run. Minibatch 64, 64 steps, plain SGD. A run's seed sets the
  init and the batch order. Loss read: final test MSE; non-finite = diverged.
- Arms: δ ∈ {0 (control), 1/8, 1/4, 1/2}. The plant multiplies every group's engine lr by (n/64)^δ (a wrong lr width
  exponent, the same on every parameter). Each arm is trained separately on its own seeds (1000·arm + seed).
- lr search, the same blind procedure in every (arm, width) cell: coarse grid log2(base lr) ∈ {c−6, …, c+2} step 1
  (c fixed by a pilot at width 64, control arm, seed 99, not reused); fine grid = coarse seed-mean argmin ± 1 octave
  at step 1/4. If the fine argmin sits on the fine grid's edge the fine grid is re-centred once.
- Seeds: 5 per cell (≥ 3 required).
- Optimum estimate per (arm, width, seed): the fine-grid argmin of log loss, refined by the three-point parabola
  through its neighbours (grid argmin where a neighbour is missing or diverged). Units: octaves (log2 base lr).

## Predictions

P1 (regret). Base lr tuned at width 64 (seed-mean grid winner, control arm) and transferred by the engine's rule:
regret(n) = loss(n, transferred lr) − loss(n, grid winner at n), relative to the winner's loss, falls with width.
The winner at n is picked leaving the scored seed out. Primary reading: proxy 64 → n; also reported: n/2 → n.
Verdict: holds if the regret's log-log slope against n is negative with a 90% seed-bootstrap interval excluding 0.

P2 (plant). In arm δ the optimum at width n sits at shift(n) = −δ·log2(n/64) octaves from the control arm's optimum at
that width. Since the plant is a common lr factor this is an exact reparametrisation; the measurement tests the
estimator (search + parabola) and yields its noise. Verdict per δ: the fitted slope of (arm optimum − control optimum)
against log2 n equals −δ within its 95% interval, and each per-width mean shift is within 2 s.e. of −δ·log2(n/64).

P3 (control). δ = 0: the engine's optimum drift slope over 64 → 2048 is reported with its interval; exact transfer
predicts 0 asymptotically (finite-width drift at the small widths is a finding, not a failure of P2).

## Power table (the deliverable)

- Noise: σ = pooled within-cell s.d. of the per-seed optimum estimates (all arms; reported per width too).
- Gate modelled: over a width design W with S seeds per width, OLS slope b̂ of the optimum against log2 n;
  end-to-end shift D̂ = b̂·log2(n_max/n_min), s.e. = σ·span/√(S·Sxx). Detect when |D̂| − 1.645·s.e. > τ,
  τ = 1/12 octave (shift over the design's span). This reading of "tolerance" is my choice; the table also gives the
  per-octave-slope reading (|b̂| − 1.645·se_b > τ).
- Table: for each δ and each design (2 to 6 widths within 64..2048), power at S = 3, 5, 8 and the least S with power
  ≥ 0.8 and ≥ 0.9 (normal theory with the measured σ), the false-alarm rate at δ = 0 (zero drift, and the measured
  control drift), and an empirical check: seed-bootstrap detection rates from the planted arms' actual estimates.

## Outcome rule

DONE if P2 holds for all δ and the table is produced; NEGATIVE if P1 or P2 fails on data; BLOCKED if the shipped SGD
path cannot run. Nothing above is changed after the first run; deviations go to the report.
