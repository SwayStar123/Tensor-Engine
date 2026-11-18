# Batch / duration lr rule: wrong rule or out-of-regime runs?

Validation only. No engine code was changed.
- Registration: `PREREGISTRATION.md` (ac13d8d5), committed before any sweep and not edited afterwards. §4 and the
  verdict's second reading are post hoc and labelled so.
- Engine: cl-131-demos 99b68f4d, engine arm `ER` of `research/absolute_lr_adam` (engine init and per-group rules, one
  base c), dense Llama, width 128, depth 4, T = 32, char TinyShakespeare.
- Cost: about 7 CPU-hours.
  - Sweeps: 5342 s wall on 4 workers.
  - Probes and checks: about 0.7 h.
- Reproduction is bit-identical:
  - `regime.py` reproduces the replication's `dense` (b16 s400) at seeds 1 and 2, `dense_b64` and `dense_s1600`
    (`logs/repro_check.txt`, `logs/reuse_check.txt`);
  - so those three points reuse the replication's rows.

## 1. The rule and its stated regime

Under `TrainingScale.weak_force` (`tensor_engine/sde.py`) every dense Adam group gets these factors:
- lr × (B/D)^½;
- 1 − β₁, 1 − β₂ and decay × B/D;
- ε × B^−½.

So batch ×4 gives lr ×1 at fixed steps and ×2 at fixed tokens, and duration ×4 gives ×½. **In the base c, the engine
predicts a shift of 0 at every pair.** The exponent rests on two stated premises that a run can violate (`regime.py
stated`):
- **iso-horizon training dynamics:** on the visited states, A ∝ σ_step (B/D)^½. With B_simple = tr Σ / |G|², that is
  B / B_simple ∝ B / D, so **D / B_simple is the same at matched τ across the runs**. Off this family the engine's own
  `schedule` refuses ("a fixed force … every class is refused"). The engine arm asserts the family by convention
  (`weak_force`), so it never refuses.
- **two-moment dominance:** A/σ "stays on one side of 1 over the corners" of the scaled range, with the noise dominant
  (B < B_simple), by convention at the base.

## 2. Table (`logs/report.txt`, raw lines verbatim)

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
- **T** is batch ×4 at fixed tokens (25 600 sequences): 4 → 16 → 64 → 256.
- cw / cn / kw are the schedules: warmup with cosine / cosine without warmup / warmup then constant.

Columns:
- **R1** is B / B_simple at τ = ½ of the source run.
- **R2** is log₂ of B_simple(target) / B_simple(source), averaged over τ = ¼ and ½, against the 2 or 0 that the
  family requires.
- Probes are seed 1 at the grid point nearest the vertex (`results/probe.jsonl`).
- **Critical batch:** B_simple of the base run is 5 at init, 48 at τ = ¼, 81 at ½ and 435 at the end. B_simple at
  τ = ½ spans 26–241 over all the points (seed 1).

**Trends (actual-lr shift = c shift + the engine's factor; post-hoc block of `logs/report.txt`):**

| | ×4 pair, source → target | actual lr shift | engine | local exponent |
|---|---|---|---|---|
| duration | s100 → s400 | −0.75 | −1 | D^−0.37 |
| duration | s400 → s1600 | −0.40 | −1 | D^−0.20 |
| duration | s1600 → s6400 | −0.22 | −1 | D^−0.11 |
| batch, fixed tokens | b4 → b16 (below B_crit) | +1.17 | +1 | B^0.58 |
| batch, fixed tokens | b16 → b64 (crossing) | +1.25 | +1 | B^0.62 |
| batch, fixed tokens | b64 → b256 (target mean-dominated, B/B_simple 2.5) | +0.36 | +1 | B^0.18 |

- **As the horizon grows**, the duration exponent moves away from the engine's −½ toward 0. The miss grows: +0.25,
  then +0.60, then +0.78. It is not a too-few-steps transient that closes with K.
- **As B crosses the critical batch**, the square-root rule holds while the noise dominates at both ends: +0.17 and
  +0.25. It breaks once the target is mean-dominated: −0.64, with the lr growing only B^0.18.
- **Fixed steps = duration + fixed tokens**, exactly: the optima chain, so S2 = D2 + T2 = +0.60 + 0.25. The
  replication's batch miss (+0.85) is therefore its duration miss plus a passing square-root batch step.

**Schedules.**
- Warmup moves no shift by more than 0.11: D2 0.60 → 0.49, S2 0.85 → 0.74, T2 0.25 → 0.25.
- A constant lr shrinks the duration miss (D2 +0.60 → +0.35 ± 0.14, as forecast) but does not remove it, and leaves
  T2 unchanged (+0.32).
- Schedule does not explain the miss.

## 3. Pre-registered hypotheses

| | registered | result | verdict |
|---|---|---|---|
| HD | engine fails D1–D3 (> ½); shift(D3) ≥ shift(D1) − 0.3 | D1 +0.25 passes; D2 +0.60, D3 +0.78 fail; the miss grows | **partly**: no convergence, but the shortest pair passes |
| HT | passes T1, fails or degrades at T3 | T1 +0.17 ✓, T3 −0.64 ✗ | **holds**. The forecast sign at T3 (+0.5) was wrong: the lr grows less than √B, not more |
| HR | R2 fails every duration pair; R1 holds for B 4 and 16 | R2 +1.31, +0.84, +0.23 against 2; R1 0.03–0.59 | **holds** |
| HS | warmup within 0.3; constant moves D2 toward 0 | ≤ 0.11; D2-kw +0.35 | **holds** |

The lead's other forecasts missed:

| pair | forecast | measured |
|---|---|---|
| D1 | +0.6 | +0.25 |
| S1 | +0.7 | +0.33 |
| S3 | +0.3 | +0.62 |
| T3 | +0.5 | −0.64 |

## 4. Post hoc: premise robustness (not registered)

```
  D1      actual-lr shift  -0.75 (engine -1)  target B/Bs(1/2)  0.20  R2 seed 2 +1.51  mean +1.41 no
  D2      actual-lr shift  -0.40 (engine -1)  target B/Bs(1/2)  0.12  R2 seed 2 +0.35  mean +0.59 no
  D3      actual-lr shift  -0.22 (engine -1)  target B/Bs(1/2)  0.07  R2 seed 2 +0.80  mean +0.51 no
  S1      actual-lr shift  +0.33 (engine +0)  target B/Bs(1/2)  0.20  R2 seed 2 +1.14  mean +1.42 no
  S2      actual-lr shift  +0.85 (engine +0)  target B/Bs(1/2)  0.72  R2 seed 2 +0.26  mean +0.22 no
  S3      actual-lr shift  +0.62 (engine +0)  target B/Bs(1/2)  1.09  R2 seed 2 +0.94  mean +1.20 no
  T1      actual-lr shift  +1.17 (engine +1)  target B/Bs(1/2)  0.12  R2 seed 2 +0.07  mean +0.15 ok
  T2      actual-lr shift  +1.25 (engine +1)  target B/Bs(1/2)  0.72  R2 seed 2 -0.09  mean -0.37 ok
  T3      actual-lr shift  +0.36 (engine +1)  target B/Bs(1/2)  2.50  R2 seed 2 -1.60  mean -0.92 no
```

```
D / B_simple(1/2) in sequences (the iso-horizon family holds it fixed), seeds 1 | 2:
  b16_s100_cw    D   1600  59 | 33
  b16_s400_cw    D   6400  79 | 63
  b16_s1600_cw   D  25600  197 | 251
  b16_s6400_cw   D 102400  426 | 524
```

- **The single-seed B_simple is noisy at τ = ¼**, especially on short runs. With two seeds, S1 drops from R2 "ok"
  (+1.71) to "no" (+1.42), T3 from "ok" (−0.24) to "no" (−0.92), and T2 from "no" to "ok".
- **D / B_simple grows with D on every duration pair, under both seeds.** By ×1.3–1.9, ×2.5–4.0, then ×2.1–2.2 per ×4
  tokens, where the family needs ×1. No duration run at this scale is on the iso-horizon family, and it does not get
  closer at long horizons.
  - Post hoc correlation (not a fit for the engine): the duration miss follows the R2 deficit.
  - Seed-mean deficits are 0.59, 1.41 and 1.49. The misses are 0.25, 0.60 and 0.78.
- **T3's target is mean-dominated** (B/B_simple = 2.5 at τ = ½, seed 1; 3.0 seed 2). So the engine's two-moment
  dominance, which it states over both corners of the range, fails there. The registered R1 checked only the
  source: a registration defect.

## 5. Verdict

**As registered: (b).**
- §5 required every pair satisfying R1 and R2 to pass, and **T3** satisfies both as registered (source B/B_simple
  0.72; single-seed R2 −0.24) yet fails at −0.64.
- No other in-regime pair fails: S1, T1, T2-cn and T2-kw all pass.

**On the engine's own stated premises: (a) for the batch rule; (c) inside the regime for the duration rule.** This is
post hoc, from the two corrections in §4:
- **Batch.** The engine states dominance over both ends of the range, and T3's target violates it, as does S3's
  (1.09). It also fails R2 with two seeds.
  - With that, every pair inside both premises passes: T1, T2 (two-seed), T2-cn and T2-kw.
  - The square-root rule is right while the noise dominates at both ends. It fails exactly where the target becomes
    mean-dominated: the lr grows less than √B, the usual diminishing return beyond the critical batch. The lead's
    drift-matching forecast (+0.5) had the wrong sign.
- **Duration.** Every duration pair, and so every fixed-step batch pair, violates the iso-horizon premise.
  - D / B_simple grows with D instead of staying fixed, so the replication's misses (+0.85 batch, +0.60 duration)
    sit outside the rule's family.
  - That is the replication's failure mode.
  - No run here is on that family, and it moves further off as the horizon grows. **Whether D^−½ is right on the
    family is undetermined at CPU scale (c)**, and on real runs off the family it is wrong by a growing margin.
- **Not explained** by too few steps (the miss grows with K), by warmup, or by the cosine schedule (a constant lr
  reduces the miss but leaves it).

**The step that fails for real runs** is not a derivation step. It is the convention `TrainingScale.weak_force`
(A ∝ σ D^−½ with the noise dominant). The engine arm (`arms.engine_training`) asserts this convention for every run,
so the engine never reaches its own refusal for a fixed force.

## 6. Premises the engine should check on a user's run

These are not implemented: no engine change. Both are measurable from a base run and a short probe of the target run.

1. **Two-moment dominance at both ends:** B < B_simple(τ = ½) on the base and on the transferred run (B_simple = tr Σ /
   |G|² per sequence). If it fails at either end, the batch factor is undetermined. Here √B overshoots by 0.6 octave
   at B/B_simple 2.5.
2. **Iso-horizon family:** D / B_simple(τ) is the same, within √2, on the base and transferred runs at matched τ ∈ {¼,
   ½}. If it is not, the duration factor (D^−½, with its β / decay clocks) and the duration part of a fixed-step batch
   transfer are undetermined, not D^−½.
   - On this model the actual optimum went as D^−0.37 → D^−0.11 over ×64 tokens.
   - Fixed-token batch transfer needs D / B_simple unchanged, which holds here below the critical batch.

Note: B_simple from one probe seed is noisy at τ = ¼ on short runs. A check should average seeds or use τ ≥ ½.

## Files

- `PREREGISTRATION.md`: frozen.
- `regime.py`: variants, schedules, the noise-scale probe, rules and the stated premises.
- `sweep.py`: grids, extension and probes.
- `report.py`: the tables. The post-hoc blocks (second seed, target R1, D / B_simple, actual lr) were added after the
  results.
- `results/ER.jsonl`: 189 training rows.
- `results/probe*.jsonl`: the noise-scale probes:
  - `probe.jsonl`: seed 1, every point;
  - `probe_seed2.jsonl`: seed 2, nine cw points, post hoc;
  - `probe_base.jsonl`: before registration.
- `logs/`:
  - `report.txt`, `sweep.log`, `probe*.log`;
  - `repro_check.txt` and `reuse_check.txt` (bit-identity).
- Reproduce:
  - `PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare>`;
  - `python sweep.py sweep 4`;
  - `python sweep.py probe 4`;
  - `python report.py`.
