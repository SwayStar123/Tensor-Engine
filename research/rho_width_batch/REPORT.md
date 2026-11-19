# ρ against width and batch, pre-registered: report

Pre-registered in `PREREG.md` (commit `c6ce508`, pushed before any measurement run; only the recorded pilot ran
earlier). Engine at master `9ca8e43`, unchanged; nothing in the harness changed after the pre-registration. CPU only:
39 runs, **1.75 CPU-hours** (4 in parallel, ≈ 35 min wall), no divergence. Reproduce: `scan.py OUT`, then
`analyze.py OUT`.

## Short answer

**No: trained ρ does not follow the Gaussian-feature model in batch, and only weakly in width.** A user cannot assert
r_g in place of ρ on this path.

| prediction | rule (pre-registered) | measured | verdict |
|---|---|---|---|
| P1 ρ rises with n (128 vs 32) | ≥ 3/4 (L, B) pairs at z ≥ 2 | +0.013 ± 0.050, +0.035 ± 0.014, +0.086 ± 0.014, +0.109 ± 0.014 (L4B8, L4B32, L16B8, L16B32) | **PASS** (3/4) |
| P2 ρ falls with B (8 vs 32) | ≥ 5/6 (n, L) pairs at z ≥ 2 | −0.041 ± 0.031, +0.018 ± 0.013, −0.032 ± 0.066, +0.013 ± 0.042, −0.062 ± 0.042, −0.006 ± 0.015 (n32L4 … n128L16) | **FAIL** (0/6) |
| P3 quantitative, r_g fixed on (64, 4, 32), r_g ∝ B | ≥ 9/11 cells within 2 SE, all within 3 | z from −14.6 to +3.4 | **FAIL** (2/11) |
| P1–P3 on the branch-output channel | same | P1 2/4, P2 0/6, P3 2/11 | **FAIL, FAIL, FAIL** |
| P4 Spearman–Brown R = ρ_bo/ρ_SB = 1 | ≥ 10/12 cells within 2 SE | R = 0.34–0.50 in every cell | **FAIL** (0/12) |
| P5 ρ independent of L | ≥ 5/6 (n, B) within 2 SE | 4/6; −0.11 ± 0.015 at (32, 32) | **FAIL** |
| P6 β(4→16) rises with n | z ≥ 2 at each B | +0.070 ± 0.024 (B 8), +0.082 ± 0.012 (B 32) | **PASS** (both) |
| P7 ρ_SGD > ρ_Adam at (64, 4, 32) | z ≥ 2 | 0.426 ± 0.079 vs 0.396 ± 0.051 (z 0.3) | **FAIL** |

**Calibration.**
- The planted coherent case exceeds the random null by ≥ 0.33 in every cell at every fraction.
- The pre-registered ≥ 5 SE bar is met only at f = 0 and f = 0.5. Five fractions (0.05, 0.1, 0.25, 0.75, 1.0) have one
  or two 3-seed cells at 3.8–4.9 SE, all at L = 4. Those fractions are **flagged**, including two of the three late
  ones. The verdicts above do not change if late is read at f = 0.5 alone: no batch difference there reaches +2 SE,
  and one, (128, 16), is −2.6 SE, the opposite sign.
- Every cell's late per-step ρ sits ≥ 5.9 SE above its random null (0.28–0.43 against |null| ≤ 0.011).
- The shuffled-pairing null is |ρ| ≤ 0.04.

## Numbers

Late per-step ρ (mean over f = 0.5, 0.75, 1.0; each fraction is a 3-step window), whole blocks, seed mean ± SE:

| n | L = 4, B = 8 | L = 4, B = 32 | L = 16, B = 8 | L = 16, B = 32 |
|---|---|---|---|---|
| 32 | 0.345 ± 0.030 | 0.386 ± 0.009 | 0.295 ± 0.006 | 0.278 ± 0.011 |
| 64 | 0.363 ± 0.042 | **0.396 ± 0.051** (held out) | 0.345 ± 0.039 | 0.333 ± 0.013 |
| 128 | 0.359 ± 0.041 | 0.421 ± 0.011 | 0.381 ± 0.012 | 0.387 ± 0.008 |

**Model fit.** The held-out cell gives (π/2)·r_g = 99, i.e. r_g ≈ 63, 3 % of the batch's tokens. The model then
predicts:

| cell (n, L, B) | measured | predicted (r_g ∝ B) | z | predicted (r_g fixed, no batch law) | z |
|---|---|---|---|---|---|
| 32, 4, 8 | 0.345 | 0.574 | −3.7 | 0.247 | +2.0 |
| 32, 4, 32 | 0.386 | 0.247 | +3.4 | 0.247 | +3.4 |
| 32, 16, 8 | 0.295 | 0.574 | −5.2 | 0.247 | +1.2 |
| 32, 16, 32 | 0.278 | 0.247 | +0.8 | 0.247 | +0.8 |
| 64, 4, 8 | 0.363 | 0.730 | −6.1 | 0.396 | −0.5 |
| 64, 16, 8 | 0.345 | 0.730 | −6.6 | 0.396 | −0.8 |
| 64, 16, 32 | 0.333 | 0.396 | −1.2 | 0.396 | −1.2 |
| 128, 4, 8 | 0.359 | 0.844 | −9.7 | 0.567 | −3.1 |
| 128, 4, 32 | 0.421 | 0.567 | −2.7 | 0.567 | −2.7 |
| 128, 16, 8 | 0.381 | 0.844 | −14.6 | 0.567 | −3.5 |
| 128, 16, 32 | 0.387 | 0.567 | −3.4 | 0.567 | −3.4 |

What this shows:
- **Batch.** No batch effect is seen anywhere. The model predicts ρ(8)/ρ(32) ≈ 1.5–2.3 here; the measured ratio is
  0.85–1.06.
  - The pre-registered alternative fits the batch direction. The engine's batch rule keeps Adam's first moment at a
    fixed token count (1 − β1 ∝ B), so the EMA gradient's noise is B-independent. This is an explanation consistent
    with the data, not a test of it.
- **Width.** It is far weaker than the model says. The measured d log ρ/d log n is 0.03, 0.06, 0.18 and 0.24 over the
  four (L, B) pairs. The model's local exponent at these ρ is 1 − ρ ≈ 0.6–0.67. So even the r_g-fixed reading fails at
  n = 128 (6/11 within 2 SE).
- **Branch outputs.** The model's own channel (wo, w2) behaves the same way: ρ_bo = 0.25–0.42, no batch effect, and a
  width effect only at L = 16.

**Spearman–Brown.**
- Two random halves of one block's wo/w2 fan-in agree far more than two blocks do: ρ_SB = 0.73–0.91, so R ≈ 0.4.
- In the model the halves are as independent as two blocks. Here, cross-block coherence carries an extra factor
  κ̄ ≈ 0.4: block differentiation, the second assumption the p134b referee said the model lacks (A3).
- R is lower at L = 16 (0.34–0.42) than at L = 4 (0.42–0.50).

**Time course and init.** Per-step ρ at init is 0.75–0.84, falls to ≈ 0.3–0.6 within 5–10 % of the run, then sits at
0.28–0.43. The init/late ratio is 2.0–2.8, not the ≈ 5× the referee inferred from cumulative probes.

**Cumulative ρ** (θ_l(t) − θ_l(0), transported at θ(t)) is a different object:
- At L = 4 it is −0.17 to −0.29, near the −1/3 floor. At L = 16 it is −0.04 to 0.00 late (+0.02 to +0.08 at 5–25 %).
- The blocks' accumulated logit-space changes nearly cancel. A plausible reading (H, not tested) is that the final
  RMSNorm removes the common stream-growth direction: the summed change is projected out while each block's is not.
- It is not comparable to P134's 0.07–0.14, which were cosines of untransported write changes.
- Per-step ρ is the estimand the depth law needs (p134b A10, Prop 4), and it is ≈ 3–4× larger than those numbers.

**Implied β_eff** (late per-step ρ):

| n | B | β_eff(4) | β_eff(16) | two-point 4→16 |
|---|---|---|---|---|
| 32 / 64 / 128 | 8 | 0.84 / 0.85 / 0.85 | 0.94 / 0.95 / 0.95 | 0.85 ± 0.01 / 0.89 ± 0.03 / 0.92 ± 0.02 |
| 32 / 64 / 128 | 32 | 0.86 / 0.86 / 0.87 | 0.93 / 0.94 / 0.96 | 0.82 ± 0.01 / 0.86 ± 0.02 / 0.90 ± 0.01 |

The 4→16 exponent moves toward 1 with width: +0.07 to +0.08 per 4× width. The cause is P5's depth decline at small n
(ρ falls with L at n = 32 and is flat at n = 128), not a model-sized rise of ρ with n.

These per-step β values (0.82–0.92) are well above the branch-factor optima the earlier scans measured (pre-norm
−0.66 ± 0.12). The movement criterion with per-step ρ therefore does not by itself reproduce those optima. This is
consistent with p134b's point that cumulative and per-step coherence differ, and is left open here.

**SGD.** At (64, 4, 32), ρ_SGD = 0.43 ± 0.08 against Adam's 0.40 ± 0.05. The model at Adam's r_g predicts 0.50
(z −0.9), but the pre-registered SGD > Adam is not resolved by 3 seeds.

## Wall-clock per run (one thread; seed mean, training + probes)

| n | L = 4, B = 8 | L = 4, B = 32 | L = 16, B = 8 | L = 16, B = 32 |
|---|---|---|---|---|
| 32 | 26 + 5 s | 18 + 5 s | 106 + 62 s | 70 + 60 s |
| 64 | 48 + 6 s | 38 + 6 s | 178 + 77 s | 141 + 82 s |
| 128 | 93 + 8 s | 82 + 9 s | 381 + 116 s | 321 + 118 s |

SGD (64, 4, 32): 35 + 6 s. B = 8 runs take 4× the steps at a quarter of the tokens per step: 1.1–1.5× the wall-clock.

Val loss (seed mean) falls with n and L as expected: 2.18 (32, 4, 32) to 1.79 (128, 16, 32). B = 8 is 0.02–0.06 worse
than B = 32 at every (n, L) under the engine's batch rule.

## What it means for the engine's depth premise

**Assert ρ, or the exponent itself, not r_g.**
- The model's map ρ = n/(n − 1 + c·r_g) with a batch law for r_g fails both of its distinctive predictions on the
  engine's own Adam path:
  - ρ does not move with batch at fixed tokens (P2, 0/6);
  - ρ moves with width at a third of the model's rate or less (P3, P4).
- The two halves of one block's update agree twice as much as two blocks do. So cross-block coherence is not
  "width alignment seen from another block" (p134b A3/A14, refereed WRONG as a general statement; confirmed here).
- What does hold:
  - per-step ρ is Θ(1) (0.28–0.43), far above its null, at every n, B and L tested;
  - it barely depends on width, batch and depth.
- That supports the engine keeping α = 1 under the stated premise "trained per-step depth coherence bounded below"
  (p134b §5, option (a)), with ρ, or the crossover L\* = (1 − ρ)/ρ ≈ 1.3–2.6 here, as a user assertion.
- r_g is not a usable proxy: one cell's back-solved r_g (3 % of batch tokens) misses the other cells by up to 15 SE.

## Deviations and limits

- **Probes.** The held-out probe is 4 val windows (256 tokens).
- **Seeds.** 3 seeds give noisy SEs at L = 4 (only 6 block pairs per run). The held-out cell is the noisiest cell
  (SE 0.051), which also loosens P3's prediction SEs.
- **Fractions.** Two of the three late fractions are flagged by the calibration rule (above).
- **Scope.**
  - One architecture (pre-norm), one dataset.
  - Batch is varied only by 4×, at fixed tokens, under the engine's batch rule (Adam 1 − β ∝ B). A fixed-β arm would
    separate the EMA explanation from a failure of the per-minibatch law; it was not pre-registered and was not run.
