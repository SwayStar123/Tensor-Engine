# Batch / duration lr rule: wrong rule or out-of-regime runs?

Validation only. No engine code was changed.
- Registration: `PREREGISTRATION.md` (ac13d8d5), committed before any sweep and not edited afterwards. Everything
  marked *post hoc* came after the results.
- Engine: cl-131-demos 99b68f4d, engine arm `ER` of `research/absolute_lr_adam` (engine init and per-group rules, one
  base c), dense Llama, width 128, depth 4, char TinyShakespeare.
- Cost: about 7 CPU-hours.
- Reproduction is bit-identical:
  - `regime.py` reproduces `dense` (seed 2, `logs/repro_check.txt`; seed 1 via `results/probe_base.jsonl`), and also
    `dense_b64` and `dense_s1600` (`logs/reuse_check.txt`);
  - so those points reuse the replication's rows.
- An independent review recomputed every number below from the raw rows. Its overclaim findings are fixed here.

## 1. The rule and its stated regime

Under `TrainingScale.weak_force`, dense Adam gets these factors:
- lr × (B/D)^½;
- 1 − β and decay × B/D;
- ε × B^−½.

In the base c the engine predicts shift 0 at every pair. Its lr exponent rests on two stated premises:
- **iso-horizon:** A ∝ σ_step (B/D)^½ on the visited states. In terms of B_simple = tr Σ / |G|², D / B_simple is
  fixed at matched τ.
  - Off this family the engine's `schedule` refuses a fixed force.
  - The engine arm (`arms.engine_training`) asserts the family by convention for every run, so the refusal is never
    reached.
- **two-moment dominance:** the noise dominates (B < B_simple), "on one side of 1 over the corners" of the range.

R1 and R2 below test these premises with B_simple, a global-norm proxy. Adam's premise is per coordinate, so they are
indicators, not exact checks.

## 2. Results (`logs/report.txt`, raw lines)

```
Pairs (shift = target - source vertex in c; engine predicts 0; pass |shift| <= 0.5):
  pair             shift engine forecast  R1 B/Bs(1/2) R2 log2 ratio (need)
  D1       +0.25 ± 0.08 pass    0    +0.60       0.59 ok         +1.31 (2) no
  D2       +0.60 ± 0.07 FAIL    0    +0.60       0.20 ok         +0.84 (2) no
  D3       +0.78 ± 0.22 FAIL    0    +0.60       0.12 ok         +0.23 (2) no
  S1       +0.33 ± 0.17 pass    0    +0.70       0.15 ok         +1.71 (2) ok
  S2       +0.85 ± 0.10 FAIL    0    +0.85       0.20 ok         +0.19 (2) no
  S3       +0.62 ± 0.20 FAIL    0    +0.30       0.72 ok         +1.45 (2) no
  T1       +0.17 ± 0.20 pass    0    +0.20       0.03 ok         +0.22 (0) ok
  T2       +0.25 ± 0.09 pass    0    +0.25       0.12 ok         -0.65 (0) no
  T3       -0.64 ± 0.13 FAIL    0    +0.50       0.72 ok         -0.24 (0) ok
  D2-cn    +0.49 ± 0.37 pass    0    +0.60       0.19 ok         +0.74 (2) no
  S2-cn    +0.74 ± 0.36 FAIL    0    +0.85       0.19 ok         +0.69 (2) no
  T2-cn    +0.25 ± 0.14 pass    0    +0.25       0.11 ok         -0.06 (0) ok
  D2-kw    +0.35 ± 0.14 pass    0    +0.30       0.25 ok         +0.74 (2) no
  S2-kw    +0.67 ± 0.18 FAIL    0    +0.55       0.25 ok         +0.60 (2) no
  T2-kw    +0.32 ± 0.14 pass    0    +0.25       0.14 ok         -0.14 (0) ok
```

Pairs:
- **D** is duration ×4 at B 16: 100 → 400 → 1600 → 6400 steps.
- **S** is batch ×4 at 400 steps: 4 → 16 → 64 → 256.
- **T** is batch ×4 at fixed tokens: 4 → 16 → 64 → 256.
- The schedules are cw (warmup, cosine), cn (cosine from step 0, which also reaches its floor at the last step) and kw
  (warmup, constant).

Columns:
- **R1** is B / B_simple at τ = ½ of the source run.
- **R2** is the log₂ B_simple ratio at τ ∈ {¼, ½}, against 2 or 0.
- Both come from a single probe, seed 1.

**The critical batch:** the base run's B_simple is 5 at init, 48 at τ = ¼, 81 at ½ and 435 at the end. So B 4 and 16
are below it, 64 is near it, and 256 is above it.

**Pre-registered hypotheses.**

| | result | verdict |
|---|---|---|
| HD | D2 and D3 fail; D1 passes (+0.25); D3 ≥ D1 − 0.3 | partly: the miss does not shrink with K (D1 → D2 grows; D2 → D3 +0.18 ± 0.23, flat) |
| HT | T1 passes, T3 fails | holds. The forecast sign at T3 (+0.5) was wrong |
| HR | R2 fails all three duration pairs; R1 holds at B 4 and 16 | holds |
| HS | warmup within 0.3 and constant toward 0 | consistent, but within the SEs (cn ±0.37, with an outlier seed; kw −0.25 ± 0.16) |

## 3. Post hoc

**Actual-lr trends** (c shift plus the engine's factor):

| pair | actual lr shift | engine | local exponent |
|---|---|---|---|
| D1 s100 → s400 | −0.75 | −1 | D^−0.37 |
| D2 s400 → s1600 | −0.40 | −1 | D^−0.20 |
| D3 s1600 → s6400 | −0.22 ± 0.23 | −1 | D^−0.11 |
| T1 b4 → b16 | +1.17 | +1 | B^0.58 |
| T2 b16 → b64 | +1.25 | +1 | B^0.62 |
| T3 b64 → b256 | +0.36 | +1 | B^0.18 |

- **Duration.** The lr's horizon exponent sits well above the engine's −½ at every horizon tested, and shows no sign of
  approaching it.
- **Batch at fixed tokens.** √B holds while the noise dominates at both ends. It breaks when the target is
  mean-dominated: T3's target has B/B_simple 2.5 (seed 1) and 3.0 (seed 2).
- **Batch at fixed steps.** The replication's batch miss (S2 +0.85) splits through their shared b16 s1600 point into the
  duration miss (+0.60) plus a passing √B step (+0.25).

**Premise robustness, with a second probe seed:**

```
  S1      ... R2 seed 2 +1.14  mean +1.42 no
  T2      ... R2 seed 2 -0.09  mean -0.37 ok
  T3      ... R2 seed 2 -1.60  mean -0.92 no
  D1/D2/D3 ... R2 mean +1.41 / +0.59 / +0.51 (need 2): no
D / B_simple(1/2), seeds 1 | 2:  b16 s100 59 | 33,  s400 79 | 63,  s1600 197 | 251,  s6400 426 | 524
```

- The probes are noisy at both τ: seeds differ by up to ×2 at τ = ½ on short runs. The R1 / R2 marks are hard
  thresholds on one or two probes and carry no uncertainty.
- Even so, D / B_simple grows by ×1.3–4 per ×4 tokens on every duration pair under both seeds, where the family needs
  ×1. **No duration run here is on the iso-horizon family.** Over ×64 tokens it drifts ×7–16 off the family. The
  per-pair step does not grow steadily.

## 4. Verdict

**Registered rule (§5): (b).** It triggers on two grounds:
1. **T3 fails** although it satisfies the registered R1 (source end) and R2 (seed-1 probe).
   - This trigger is fragile. With the second probe seed, T3's R2 is −0.92 and violates R2.
   - T3's target also violates the dominance premise the engine states over both ends; the registered R1 checked only
     the source.
   - Without T3, every pair inside both premises passes: S1 (seed 1), T1, T2 (two seeds), T2-cn and T2-kw.
2. **The duration miss persists with no trend toward 0 as K grows** (+0.25, +0.60, +0.78 ± 0.22). This trigger is
   robust.
   - Every duration pair is outside the iso-horizon premise, so this measures the rule off its family.
   - The engine arm nonetheless applies the rule there by convention.

**Reading (post hoc, outside the registered scheme):**
- **The batch rule is right inside its stated regime ((a)).** The square-root factor holds while the noise dominates at
  both ends, and fails once the target is mean-dominated.
- **The duration rule is undetermined inside its regime ((c)).** No run at CPU scale is on the family.
- **The duration rule is wrong as applied ((b)).** The failing step is not a derivation step. It is the convention
  `weak_force` (A ∝ σ D^−½, asserted, not checked), which real runs violate.
  - Too few steps does not explain it: the miss does not close with K.
  - Neither do warmup or the cosine schedule: a constant lr lowers the miss within noise but leaves it.
- **The replication sat outside the regime on both axes:**
  - its duration pair is off the family;
  - its fixed-step batch pair inherits the duration miss.

## 5. Premise to report

- **Iso-horizon:** D / B_simple at matched τ should be the same on the base and the transferred run. If it is not, the
  duration factor (and the duration part of a fixed-step batch transfer) is undetermined.
- **Dominance at both ends:** B < B_simple on both runs. If not, the batch factor is undetermined.

Measuring either needs B_simple from training. The engine can state these premises, but checking them on a run is
outside its coefficient-only job.

## Files

- `regime.py`: variants, schedules, the noise probe, rules and stated premises.
- `sweep.py`: grids and probes.
- `report.py`: tables. Its post-hoc blocks were added after the results.
- `results/ER.jsonl`: 189 rows.
- `results/probe*.jsonl`: the probes. `probe_seed2` is post hoc.
- `logs/`.
- Reproduce:
  - `PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare>`;
  - `python sweep.py sweep 4`;
  - `python sweep.py probe 4`;
  - `python report.py`.
