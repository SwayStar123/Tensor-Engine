# Pre-registration: is the engine's batch / duration lr miss a wrong rule or an out-of-regime run?

Committed before any sweep of this study. The only runs made before it:
- one probe of the base run (B 16, 400 steps, c = 2⁻⁸·⁵, seed 1; `results/probe_base.jsonl`), to place the batch
  points around the critical batch;
- one reproduction row (seed 2, `logs/repro_check.txt`).

Nothing below changes afterwards. Anything decided later is labelled post hoc in `REPORT.md`. Validation only: no
engine change.

## 1. The rule and what it claims

The engine arm (`research/absolute_lr_adam/engine_arm.py`, kind `ER`) derives its coefficients under
`TrainingScale.weak_force` (`tensor_engine/sde.py`, engine at cl-131-demos 99b68f4d). For dense Adam at ratios B/B₀ and
D/D₀ (D = tokens), every group gets:
- lr × (B/D)^½ relative to the base (B₀ 16, D₀ = 400·16·32);
- 1 − β₁, 1 − β₂ and weight decay × B/D (the clock rules);
- ε × B^−½.

So batch ×4 at fixed steps gives lr ×1; duration ×4 gives lr ×½; batch ×4 at fixed tokens gives lr ×2, the square-root
rule. **In the base constant c, the engine predicts a shift of 0 at every pair below.**

Stated premises (`regime.py stated`) on which the lr exponent rests:
- **iso-horizon training dynamics**: on the visited states, the mean gradient A, read at the parameter's batch and
  tokens, scales as the step's noise times (B/D)^½. With per-use noise σ fixed, that is A ∝ σ D^−½. Off this family
  "no lr keeps both [drift and diffusion] Θ(1)" and the engine refuses; the arm asserts the family by convention.
- **two-moment dominance**: A/σ = 0.5 at the base point, so the step noise dominates the mean (convention, "asserted
  there, not derived").
- **uniform terminal-risk transfer**: the tuned optimum follows the matched lr (the matched trajectory is also the
  loss-optimal one, up to an ε_K that is small only asymptotically in K = D/B).
- slow-memory OU limit, β clock kept, filtered step RMS, step diffusion (the SDE limit itself, K → ∞).

**Measurable form of the premises.** For B_simple = tr Σ / |G|² (per sequence; McCandlish et al. 2018), the per-step
mean-to-noise ratio is (A/σ_step)² = B / B_simple. Measured at matched fractions τ of the run:
- **R1 (noise dominance):** B < B_simple(τ) at τ = ½ in the source run.
- **R2 (iso-horizon):** (A/σ_step)² ∝ B/D, i.e. B_simple(τ) ∝ D between the two runs of a pair.
  - Duration and fixed-step batch pairs: B_simple ×4.
  - Fixed-token pairs: B_simple ×1.
  - Holds if the measured log₂ ratio, averaged over τ ∈ {¼, ½}, is within ½ of the required one (2 or 0).
- The engine's prediction is claimed only where R1 and R2 hold, asymptotically in K.

Base probe (made before this file, seed 1): B_simple = 5.0 at init, 48 at τ = ¼, 81 at ½, 435 at 1. **The critical
batch mid-run is ~50–80 sequences**, so B 4 and 16 sit below it, 64 near it, and 256 above it.

## 2. Already known (seen, not a test)

The replication's three engine-arm optima chain exactly: (b16, 400) → (b64, 400) = (b16, 400) → (b16, 1600) + (b16,
1600) → (b64, 400). So the fixed-step batch miss (+0.85) **is** the duration miss (+0.60) plus the fixed-token batch
shift (+0.25 ± 0.09, within ½). This decomposition motivates the design, and those pairs are reported but are not tests.

## 3. Points and pairs

Points are (batch, steps, schedule). Engine arm, dense model (width 128, depth 4, T = 32). AdamW at base β (0.9, 0.95),
ε 1e−8, wd 0.1, each rendered through the rules above. Schedules:
- **cw**: 2% warmup, cosine to 10% (the replication's);
- **cn**: cosine from step 0 to 10%, no warmup;
- **kw**: 2% warmup, then constant.

| pair | source → target | axis | B / B_crit | engine shift (c) | lead forecast (c) |
|---|---|---|---|---|---|
| D1 | b16 s100 → b16 s400, cw | duration ×4, short | below | 0 | +0.6 |
| D2 | b16 s400 → b16 s1600, cw | duration ×4 (seen: +0.60) | below | 0 | (+0.60) |
| D3 | b16 s1600 → b16 s6400, cw | duration ×4, long | below | 0 | +0.6 |
| S1 | b4 s400 → b16 s400, cw | batch ×4, fixed steps | below | 0 | +0.7 |
| S2 | b16 s400 → b64 s400, cw | batch ×4, fixed steps (seen: +0.85) | crossing | 0 | (+0.85) |
| S3 | b64 s400 → b256 s400, cw | batch ×4, fixed steps | above | 0 | +0.3 |
| T1 | b4 s6400 → b16 s1600, cw | batch ×4, fixed tokens | below | 0 | +0.2 |
| T2 | b16 s1600 → b64 s400, cw | batch ×4, fixed tokens (seen: +0.25) | crossing | 0 | (+0.25) |
| T3 | b64 s400 → b256 s100, cw | batch ×4, fixed tokens | above | 0 | +0.5 |
| D2-cn, S2-cn, T2-cn | as D2, S2, T2 with cn | no warmup | | 0 | +0.6, +0.85, +0.25 |
| D2-kw, S2-kw, T2-kw | as D2, S2, T2 with kw | constant lr | | 0 | +0.3, +0.55, +0.25 |

The lead's forecasts are a competing hypothesis, not the engine's. Their basis:
- the replication's three optima fit lr* ∝ B^0.62 D^−0.2;
- fixed-token batch shifts should break above the critical batch, with the sign of drift matching (η ∝ 1/K), so T3
  > 0;
- above the critical batch at fixed steps, the actual optimum should barely move (S3 small);
- a constant schedule keeps a noise floor that annealing removes, so the lr should fall faster with horizon (smaller
  D-kw miss).

**Main hypotheses:**
- **HD (duration).** The engine fails D1–D3, with shift > +½. **The miss does not shrink as the horizon grows**:
  shift(D3) ≥ shift(D1) − 0.3.
- **HT (square-root batch rule).** The engine passes T1 (below the critical batch). It fails, or degrades, at T3 (above
  it).
- **HR (premises).** R2 fails on every duration pair: B_simple grows less than ×4 per ×4 tokens at matched τ. R1 holds
  for B 4 and 16.
- **HS (schedule).** Warmup changes no shift by more than 0.3. The constant schedule moves D2's miss toward 0.

## 4. Method

- **Sweep.** For each point, a 5-point half-octave grid of log₂ c centred on the forecast vertex (rounded to the
  half-octave), seeds 1, 2 and 3. Centres: b16 s100 −9.0; b16 s6400 −7.0; b4 s400 −9.5; b256 s400 −7.5;
  b4 s6400 −8.0; b256 s100 −7.0; under cn and kw: b16 s400 −8.5, b16 s1600 −8.0, b64 s400 −7.5.
  - While the seed-mean minimum sits on the grid edge, the next half-octave point outward is added, all seeds.
  - The two `dense` replication points are reused row for row: b16 s400 = `dense` and b16 s1600 = `dense_s1600`, from
    `absolute_lr_adam/results/ER.jsonl` and `model_kappa_replication/results/ER.jsonl`. b64 s400 is `dense_b64`.
  - `regime.py` reproduces `dense` bit for bit (b16 s400 cw, c = 2⁻⁸·⁵, seeds 1 and 2: val 1.98463497 and 2.00193405,
    identical). One row each of b64 s400 and b16 s1600 is rerun as a further check.
- **Optimum.** The parabola vertex of the 3-seed mean curve through the best point and its neighbours, and the
  per-seed vertices' SE (`absolute_lr_adam/analyze.py`, unchanged).
- **Pass.** |shift in c| ≤ ½ octave on the point estimate. ± is the root-sum-square of the two vertices' SEs, reported
  but not used to pass.
- **Premises.** One probe run per point (`regime.py probe`) at the grid point nearest the vertex, seed 1. It records
  B_simple = tr Σ / |G|² at τ = 0, ¼, ½ and 1, from 128 minibatches of 8 sequences on an independent generator, plus
  the val loss there.

## 5. Verdict rule (decided now)

- **(a)** The rule is right inside its regime and the replication sat outside it. Requires:
  - every pair where R1 and R2 hold passes;
  - every failing pair violates R1 or R2;
  - and at least one pair satisfies both, so the regime is non-empty at this scale. Then the premise to report is
    whichever of R1 / R2 the failures violate.
- **(b)** The rule is wrong. Either a pair satisfying R1 and R2 fails, or the duration miss persists (HD) with no trend
  toward 0 as K grows. The failing step is named.
- **(c)** Undetermined at CPU scale. Either no pair satisfies R1 and R2, or the SEs straddle the ½ boundary on the
  pairs that decide.

## 6. Budget

- About 12 CPU-hours cap. One unit = 400 steps × B 16 ≈ 27 s on one core.
- New points (cw): b16 s100, b4 s400 (¼ unit each); b4 s6400, b256 s100 (4 units each); b256 s400, b16 s6400 (16
  units each).
- Schedules: b16 s400, b16 s1600 and b64 s400 under cn and kw (9 units each schedule).
- About 15–18 runs per point, plus one probe each: about 8.5 CPU-hours.
- If short, drop in this order: S2-cn / T2-cn, the kw batch pairs, S3. D3, T1, T3 and D2-kw are never dropped.
