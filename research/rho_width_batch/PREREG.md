# Does trained cross-block coherence ρ follow the Gaussian-feature model in width and batch? Pre-registration

Committed and pushed before any measurement run. Only the pilot below ran earlier. Engine at master `9ca8e43`, unchanged.
CPU only (4 cores, torch 2.15 CPU, Python 3.13; the data are this interpreter's standard library, so absolute losses
differ from the Windows studies).

## Question

The refereed model (`pro_answers/verify/p134b.md`, answer A §2–4 on branch `pro-answers`) gives, for a block's
branch-output update under sign / SGD steps with independent Gaussian features of width n and a common backward signal:

- ρ_sign = n/(n − 1 + (π/2)·r_g), ρ_SGD = n/(n + 1 + r_g);
- late in training, for a white gradient, 1/r_g = 1/B_eff + 1/r_pop (B_eff ∝ batch tokens).

If trained ρ follows this in n and B, a user could assert one data statistic r_g in place of ρ. This study tests that on
the engine's own training path.

## Setup

- **Model**: the pre-norm `Net` of `research/attnres_depth/models.py` (copied unchanged into `models.py`): byte-level LM,
  head dim 16, SwiGLU 11n/4, one attention + one MLP sublayer per block, vocab 256, seq 64.
- **Engine path**: `trace` at width 64, depth 4 (axes width, depth), `derive_for`, `parameterize(..., MultiplierFree())`,
  `traced.init_`, `traced.param_groups`, `EngineOptimizer`. Batch: the engine's own batch rule
  (`sde.parameter_schedules` under `TrainingScale.weak_force()`, its stated convention), applied at fixed tokens from the
  base point B0 = 32. For Adam that is lr ∝ B^½, ε ∝ B^-½, 1 − β1 and 1 − β2 ∝ B.
- **Training**: 819,200 tokens per run (B = 32 → 400 steps, B = 8 → 1600), 5 % warmup + cosine, base Adam (0.9, 0.99),
  ε 1e-8, base lr 2^-5.5 at every cell (no per-cell tuning: the engine transfers it).
- **Grid** (Adam): n ∈ {32, 64, 128} × B ∈ {8, 32} sequences (512 / 2048 tokens, 4× apart) × L ∈ {4, 16} × seeds
  {0, 1, 2}: 36 runs. **SGD arm**: the engine's SGD rules, n = 64, L = 4, B = 32, base lr 2^-1, 3 seeds. B = 8 is not
  run for SGD: it would rest on the engine's SGD batch rule (lr ∝ B² at fixed tokens), which this study does not test.
- **Pilot** (seed 0, n = 64, L = 4, no probes; val loss):
  - Adam B = 32 at base 2^-6.5 / −5.5 / −4.5: 2.051 / **2.035** / 2.099. This confirms the earlier studies' 2^-5.5.
  - Adam B = 8 under the batch rule at base −5.5 / −4.5: 2.054 / 2.038. The transferred lr costs 0.016 nats; kept.
  - SGD B = 32 at 2^-2 / −1 / 0 / 1 / 3 / 5: 2.296 / **2.216** / 5.55 / diverged ×3.
  - Timing: n = 128, L = 16, B = 32 trains at 0.78 s/step on one thread.

## Statistics (`train.py`)

Probes run on a fixed held-out batch: the first 4 val windows, 256 tokens. Logits are vocab-centred (the softmax gauge).
Each block's update is transported to the logits by one JVP from the block's input through the blocks above it. Probes
are taken at fractions f ∈ {0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0} of the run.

- **Per-step ρ (primary)**: the mean pairwise cosine over the L blocks of the transported one-step updates
  Δθ_l = θ_l(t+1) − θ_l(t), with all parameters of block l. It is averaged over a window of 3 consecutive steps
  starting at round(f·T); the last window ends at T.
- **Cumulative ρ**: the same, with θ_l(t) − θ_l(0) transported at θ(t).
- **Branch-output channel (secondary)**: the per-step update restricted to wo and w2 (the model's own channel; fan-in
  n and 11n/4).
- **Late** value: the mean over f ∈ {0.5, 0.75, 1.0}. All verdicts use late values. Every fraction is reported.
- **Nulls**, at the first window step of every fraction:
  - *random*: each block's tangent is i.i.d. Gaussian with each tensor's RMS equal to its actual step's. This is the
    incoherent value given the shared readout.
  - *shuffled*: block l's step at fraction f paired with block m ≠ l's step at every other fraction.
- **Planted coherent case**: tangent_l = ∇_{θ_l}⟨c, logits⟩ for one fixed random vocab-centred c. Every block descends
  one common target.
- **Split-half (Spearman–Brown)**: the branch-output step restricted to a fixed random half of each matrix's fan-in
  columns and to its complement. ρ_½ is the mean over blocks of the halves' cosine, and ρ_SB = 2ρ_½/(1 + ρ_½). In the
  model the halves are two width-n/2 blocks, so ρ_SB = ρ (p134b A7).
- **SE**: the seed SD/√3 of a cell's per-run values. Ratios and β use a seed bootstrap within cells.

## Predictions and pass/fail rules (all fixed now)

Primary statistic: late per-step ρ over whole blocks. P1–P3 are repeated on the branch-output channel as secondary,
under the same rules.

- **P1, width.** ρ rises with n at fixed B and L. For each of the 4 (L, B) pairs, D = ρ(128) − ρ(32) and
  z = D/SE(D); the pair passes if z ≥ 2.
  - **PASS** if ≥ 3 of 4 pairs pass and none has z ≤ −2. Otherwise **FAIL**.
- **P2, batch.** ρ falls with B at fixed n and L. For each of the 6 (n, L) pairs, D = ρ(B=8) − ρ(B=32), with the same
  z rule.
  - **PASS** if ≥ 5 of 6 pass and none has z ≤ −2. Otherwise **FAIL**.
- **P3, quantitative.** The held-out cell is (n, L, B) = (64, 4, 32), the prior studies' operating point. From its seed
  mean ρ_H, take x = (π/2)·r_g = 64(1/ρ_H − 1) + 1.
  - Predict every other cell as ρ = n/(n − 1 + x·B/32): r_g ∝ batch tokens (the white floor with r_pop ≫ B_eff, the
    regime P134's back-solve implied), r_g independent of n and L.
  - z = (measured − predicted)/√(SE² + SE_pred²), where SE_pred propagates ρ_H's SE.
  - **PASS** if ≥ 9 of the 11 cells have |z| ≤ 2 and all have |z| ≤ 3. Otherwise **FAIL**.
  - Reported without verdict: L = 4 and L = 16 separately, and the r_g-fixed reading (r_pop ≪ B_eff, no batch
    dependence).
  - Illustrative values (the measured ρ_H fixes the real ones):

    | ρ_H | n = 32, B = 32 / 8 | n = 64, B = 8 | n = 128, B = 32 / 8 |
    |---|---|---|---|
    | 0.05 | 0.026 / 0.095 | 0.174 | 0.095 / 0.297 |
    | 0.10 | 0.053 / 0.183 | 0.309 | 0.182 / 0.472 |
    | 0.20 | 0.111 / 0.336 | 0.503 | 0.333 / 0.669 |

    At ρ_H = 0.1 the model predicts ρ(128)/ρ(32) = 3.4 (B = 32) and ρ(B=8)/ρ(B=32) = 3.1 (n = 64).
  - **Alternative reading, stated now.** The engine's batch rule scales 1 − β1 ∝ B, so Adam's first moment averages a
    fixed number of tokens (≈ 20k) at both B. If the relevant r_g is that of the EMA gradient (p134b A §4.2), ρ need
    not move with B. That would fail P2 and P3 while fitting the r_g-fixed column. This reading is reported, not used
    to rescue a verdict.
- **P4, Spearman–Brown (secondary).** For the late branch-output channel, R = ρ_bo/ρ_SB = 1. A cell passes if
  |R − 1| ≤ 2 SE.
  - **PASS** if ≥ 10 of 12 cells pass.
- **P5, depth (secondary).** The model has ρ independent of L. A pair (n, B) passes if |ρ(16) − ρ(4)| ≤ 2 SE.
  - **PASS** if ≥ 5 of 6 pairs pass.
  - P134's pre-norm cumulative slope (−0.24 per log L) predicts a FAIL here if it carries over to per-step ρ.
- **P6, implied β_eff (secondary).** Reported: β_eff(L) = ½ + ½·Lρ/(1 + (L−1)ρ) at each cell, and the two-point
  exponent β(4→16) = ½·log(S16/S4)/log 4 with S_L = L(1 + (L−1)ρ_L).
  - Prediction: β(4→16) rises with width. At each B, β(128) − β(32) ≥ 2 SE passes.
  - Illustrative, at ρ_H = 0.1 and B = 32: 0.66 / 0.74 / 0.82 at n = 32 / 64 / 128, moving toward 1.
- **P7, SGD (secondary, H: it assumes equal r_g on both trajectories).** ρ_SGD > ρ_Adam at (64, 4, 32): z ≥ 2 passes.
  The formula value n/(n + 1 + r_g), with r_g from the Adam held-out cell, is reported.

**Detector calibration** (required before reading any verdict):

- At every fraction, every cell's seed-mean plant − random must be ≥ 5 SE (the min over cells is printed). If this
  fails at some fraction, that fraction's statistics are flagged.
- Each cell's late per-step ρ is reported against its random null. A cell with z < 3 is reported as "at the null", and
  its P1–P3 contribution is kept but flagged.
- The detector must be able to fire at different times: the plant fires at every fraction, and the measured ρ is read
  at seven.
- Init (f = 0) ρ is reported against late ρ: the referee's ≈5× warning.

## What each outcome means for the engine

- **P1–P3 pass**: r_g is a usable single data statistic for this architecture and optimizer. A user could assert r_g
  (with its batch law), and the engine could report ρ(n, B) and the crossover L\* = (1 − ρ)/ρ.
- **P1, P2 pass, P3 fails**: the direction is right but the law is not quantitative. ρ stays a user assertion.
- **P1 or P2 fail**: r_g is not a substitute for ρ on this path. Then ρ (or the depth exponent itself) is the
  assertion.

## Reproduce

`python research/rho_width_batch/scan.py OUT`, then `python research/rho_width_batch/analyze.py OUT`.
