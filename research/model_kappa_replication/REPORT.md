# Engine rules × κ_model: pre-registered replication. It does not replicate.

Validation only. No engine code was changed.
- Registration: `PREREGISTRATION.md` (commit 7b243e25, before any reading or run).
- Predictions: `PREDICTIONS.md` (02c1d721, init readings only, before any training sweep).
- Neither was edited afterwards. Everything in §4 is post hoc.
- Same setup, sweeps and SE method as the first test (`research/rules_model_kappa`). The code reproduces its rows
  bit for bit: 3 training runs and 52 κ rows were compared.
- Cost: about 6.0 CPU-hours in total.
  - Sweeps: 4.5 h (global 66 min, engine 77 min, 2 workers each).
  - κ and curvature: 1.2 h.
  - Post-hoc checks: 0.3 h.

## 1. Table (`logs/predict.txt`, raw lines verbatim)

Error = measured shift − predicted shift of the optimum, in octaves of each predictor's own lr parameter. ✓ means
|error| ≤ ½.

| pair | global | rules | kappa | rules*kappa | kappa+f | rules*kappa+f | rules*kappa_naive |
|---|---|---|---|---|---|---|---|
| dense_d8 | -0.68 ± 0.21 ✗ | +0.16 ± 0.16 ✓ | -0.09 ± 0.21 ✓ | +0.10 ± 0.16 ✓ | -0.89 ± 0.57 ✗ | +0.45 ± 0.21 ✓ | +0.10 ± 0.16 ✓ |
| dense_b64 | +0.55 ± 0.05 ✗ | +0.85 ± 0.10 ✗ | +0.70 ± 0.06 ✗ | +0.85 ± 0.10 ✗ | +0.69 ± 0.07 ✗ | +0.85 ± 0.10 ✗ | +1.00 ± 0.10 ✗ |
| dense_s1600 | -0.32 ± 0.24 ✓ | +0.60 ± 0.07 ✗ | -0.32 ± 0.24 ✓ | +0.60 ± 0.07 ✗ | -0.32 ± 0.24 ✓ | +0.60 ± 0.07 ✗ | -0.14 ± 0.08 ✓ |
| dense_h8 | +0.00 ± 0.09 ✓ | +0.36 ± 0.14 ✓ | -0.01 ± 0.09 ✓ | +0.34 ± 0.14 ✓ | +0.17 ± 0.10 ✓ | +0.65 ± 0.15 ✗ | +0.34 ± 0.14 ✓ |
| dense_gelu | +0.03 ± 0.43 ✓ | +0.38 ± 0.40 ✓ | +0.41 ± 0.43 ✓ | +0.72 ± 0.40 ✗ | +0.25 ± 0.46 ✓ | +0.79 ± 0.49 ✗ | +0.72 ± 0.40 ✗ |
| dense_tied | -0.60 ± 0.05 ✗ | -0.57 ± 0.11 ✗ | -0.89 ± 0.10 ✗ | -0.86 ± 0.14 ✗ | -1.41 ± 0.17 ✗ | -1.45 ± 0.46 ✗ | -0.86 ± 0.14 ✗ |
| dense_out2 | +0.35 ± 0.27 ✓ | +0.17 ± 0.08 ✓ | -0.56 ± 0.27 ✗ | -0.77 ± 0.09 ✗ | -0.43 ± 0.28 ✓ | -1.18 ± 0.50 ✗ | -0.77 ± 0.09 ✗ |
| dense_out4 | +0.74 ± 0.07 ✗ | +1.24 ± 0.14 ✗ | -1.13 ± 0.07 ✗ | -0.67 ± 0.14 ✗ | -0.81 ± 0.14 ✗ | n/a | -0.67 ± 0.14 ✗ |
| gdn_r11 | +0.24 ± 0.12 ✓ | +0.05 ± 0.18 ✓ | +0.31 ± 0.13 ✓ | +0.09 ± 0.18 ✓ | n/a | n/a | +0.09 ± 0.18 ✓ |
| dense_unit4 (control) | +0.00 ± 0.07 ✓ | +0.00 ± 0.08 ✓ | +0.54 ± 0.07 ✗ | +0.62 ± 0.11 ✗ | +0.54 ± 0.07 ✗ | +0.62 ± 0.11 ✗ | +0.62 ± 0.11 ✗ |
| dense_nobc (control) | -0.03 ± 0.11 ✓ | +0.04 ± 0.08 ✓ | -0.86 ± 0.11 ✗ | -0.84 ± 0.08 ✗ | -0.85 ± 0.11 ✗ | -0.82 ± 0.08 ✗ | -0.84 ± 0.08 ✗ |
| dense_out8 (retro) | +1.79 ± 0.08 ✗ | +2.09 ± 0.22 ✗ | -1.07 ± 0.08 ✗ | -0.81 ± 0.23 ✗ | -0.42 ± 0.22 ✓ | n/a | -0.81 ± 0.23 ✗ |
| dense_unit16 (post hoc control) | +0.00 ± 0.00 ✓ | +0.00 ± 0.00 ✓ | +0.07 ± 0.11 ✓ | +0.41 ± 0.14 ✓ | n/a | n/a | +0.41 ± 0.14 ✓ |
| dense_unit64 (post hoc control) | +0.00 ± 0.00 ✓ | +0.00 ± 0.00 ✓ | n/a | n/a | n/a | n/a | n/a |

```
Test pairs (9):
global             pass 5/9 (0 undetermined); rms error 0.46
rules              pass 5/9 (0 undetermined); rms error 0.60
kappa              pass 5/9 (0 undetermined); rms error 0.60; shuffled-prediction pass rate 0.46 vs 0.56, p = 3.7e-01 (20000 shuffles)
rules*kappa        pass 3/9 (0 undetermined); rms error 0.62; shuffled-prediction pass rate 0.44 vs 0.33, p = 9.2e-01 (20000 shuffles)
kappa+f            pass 4/9 (1 undetermined); rms error 0.73; shuffled-prediction pass rate 0.44 vs 0.50, p = 5.0e-01 (20000 shuffles)
rules*kappa+f      pass 1/9 (2 undetermined); rms error 0.91; shuffled-prediction pass rate 0.37 vs 0.14, p = 9.8e-01 (20000 shuffles)
rules*kappa_naive  pass 4/9 (0 undetermined); rms error 0.62; shuffled-prediction pass rate 0.43 vs 0.44, p = 6.0e-01 (20000 shuffles)
Axis pairs (depth, batch, duration):
global             pass 1/3 (0 undetermined); rms error 0.54
rules              pass 1/3 (0 undetermined); rms error 0.61
kappa              pass 2/3 (0 undetermined); rms error 0.45; shuffled-prediction pass rate 0.44 vs 0.67, p = 3.3e-01 (20000 shuffles)
rules*kappa        pass 1/3 (0 undetermined); rms error 0.60; shuffled-prediction pass rate 0.33 vs 0.33, p = 1.0e+00 (20000 shuffles)
```

**Measured shifts and predictions** (global / engine arm). The optima and per-seed vertices are in `logs/analyze.txt`.

| pair | measured (global) | measured (engine) | κ alone | rules × κ |
|---|---|---|---|---|
| d8 vs d2 | −0.68 ± 0.21 | +0.16 ± 0.16 | −0.59 | +0.06 |
| b64 | +0.55 ± 0.05 | +0.85 ± 0.10 | −0.14 | 0 |
| s1600 | −0.32 ± 0.24 | +0.60 ± 0.07 | 0 | 0 |
| h8 | +0.00 | +0.36 | +0.01 | +0.02 |
| gelu | +0.03 ± 0.43 | +0.38 ± 0.40 | −0.38 | −0.35 |
| tied | −0.60 | −0.57 | +0.29 | +0.29 |
| out2 | +0.35 | +0.17 | +0.91 | +0.94 |
| out4 | +0.74 | +1.24 | +1.87 | +1.91 |
| r11 | +0.24 | +0.05 | −0.07 | −0.03 |

## 2. Pre-registered verdicts

| hypothesis | registered | result | verdict |
|---|---|---|---|
| H1 replication | rules × κ ≥ 7/9 | 3/9, rms 0.62 | **fail** |
| H2 exponents add value | axis pairs: rules × κ ≥ 2/3, κ alone ≤ 1/3 | rules × κ 1/3, κ alone 2/3 | **fail** (reversed) |
| H3 controls fire | C1 error +2 ± 0.25; C2 ≈ −1 | C1 +0.54 / +0.62; C2 −0.86 / −0.84 | C2 **pass**; C1 fires but at the wrong size: **fail** as registered |
| H4 logit multiplier | uncorrected: out2 ✓, out4 ✗ with error < 0; corrected: both ✓; truth in (0, log₂ 1/m) | out2 ✗ (−0.56 / −0.77), out4 ✗ (−1.13 / −0.67); corrected global: out2 ✓, out4 ✗; corrected engine: out2 ✗, out4 undetermined; truth in range in both arms | **fail** (only the sign and the bound hold) |
| H5 null | rules × κ above shuffle, p < 0.05 | 0.33 vs 0.44, p = 0.92 | **fail** |

Taken together, the predictor does no better than chance on new variants. The best predictor here is "one global lr"
(rms 0.46). It ties κ alone and the engine rules on pass count (5/9).

**Per finding:**
- **Depth (d2 → d8):** κ alone (−0.09) and the engine rules (+0.16) both pass.
  - The engine's depth rule is CompleteP-like: wo and w2 lr and init ∝ 1/L. With it the engine-arm optimum moves
    +0.16, against −0.68 for one global lr.
  - This is the one axis where the exponents work.
- **Batch ×4 (tokens ×4):** every predictor fails. The truth is +0.55 in the global lr and +0.85 in the engine base.
  - The engine's weak-force rule gives lr ×1 (√B × tokens^−½). The data want about B^0.27 in the global arm.
  - κ alone predicts the wrong sign (−0.14), as H2 anticipated: the sign step is better aligned at batch 64.
- **Duration ×4:** κ alone (= global, prediction 0) passes, at −0.32 ± 0.24. The engine fails at +0.60.
  - The engine's lr ×½ (tokens^−½), with its β and wd clocks, overcorrects. Net, the engine arm's actual lr moves
    −0.40 octave, not −1.
- **Tying:** all fail. The optimum drops 0.6 octave while κ rises (+0.29).
- **Logit multipliers:** the failure has no onset threshold.
  - The out2 error is already −0.56 / −0.77. The truth is roughly 35–60% of κ's log₂(1/m): global 0.35, 0.74, 1.79
    for m = ½, ¼, ⅛.
  - The registered correction f (§3) has the wrong sign at init: f ≈ −0.3, i.e. the feature curvature *reduces* the
    stiffness. It helps the global arm only by accident of its m-dependence, and is undetermined in the engine arm
    for out4 and out8 (f_B < −1).
  - The theory's qualitative claims hold: the truth lies between 0 and log₂(1/m), and κ overshoots in every case. Its
    proposed second statistic does not fix the overshoot.
- **h8, r11 (and gelu, within its 0.4 SE):** small true shifts, passed by everything near 0. These are the pairs that
  made the first test's ½-octave window look easy.

## 3. Calibration

- **C1 (exact).** Training is bit-identical to dense:
  - all 21 sweep rows in each arm were compared, differing in 0;
  - so were unit16 and unit64 at 2^−8.5, seed 1 (`logs/posthoc_identity.txt`).
- **κ at c_op moves only 0.54–0.62 octave for a 4× lr unit.** κ_unit(c) = k·κ(kc), and the one-step loss drop at c_op
  is already sub-linear in c: it grows only 2^0.54 from c to 4c.
- So the finite-step κ partly cancels lr-unit changes, by saturation rather than by design. C1 fires, but marginally.
- **C2** moves κ 0.83–0.88 octave. The optimum does not move (−0.03 / +0.04), and both κ predictors fail by
  −0.85. **The comparison can fire.**
- **Shuffled null:** on these 9 pairs the shuffle passes 0.44 against rules × κ's 0.33. The first test's p = 10⁻⁴
  does not carry over.

## 4. Post hoc (not registered)

- **No exact control reaches the brief's ≥ 1 octave κ move at the registered step size.**
  - unit16 moves κ only 0.07 (global) and 0.41 (engine) octave, and passes: saturation makes κ ∝ 1/c.
  - At unit64 the first step at c_op raises the probe loss, so κ ≤ 0 and every κ predictor is undetermined.
  - The κ response to a pure unit change is non-monotone: 0.54 (×4), 0.07 (×16), undefined (×64). This is a defect
    of the finite-step definition. A first-order (tangent) κ would move by exactly log₂ k, but the first test found
    it unusable for delta mixers.
- **An exact abc reparameterisation cannot move κ at all** (PREREGISTRATION §7: κ is a functional of the one-step
  map, which an exact symmetry preserves). The brief's suggested control is impossible for this κ.
- **The first test's 11/12** most likely mixed a selection of definition (1 of 2) with a pair set dominated by
  common-Jacobian rescales (width, res4, the mixers), which κ handles by construction. On non-rescale structural
  changes (tied, gelu, out_m), batch and duration, it does not hold.
- **Noise.** Single-seed vertices at a grid edge inflate two SEs: gelu seed 2 at −7.00 in both arms, out2 seed 1
  global at −7.20. The verdicts do not hinge on them: the pairs involved pass or fail by more than their SE, except
  gelu (rules × κ +0.72 ± 0.40).

## 5. Engine (reported, nothing changed)

- **Batch.** Under `TrainingScale.weak_force` (A ∝ σ·D^−½, noise-dominated at the base) batch ×4 at fixed steps
  gives lr ×1. Both arms measure +0.55 to +0.85 octave, a missed √B-type term.
  - The assumption is stated and conventional ("asserted there, not derived"). Here it is contradicted at the
    operating point.
  - This should go to `findings.md` as a validation contradiction of the weak-force convention at this scale.
- **Duration.** tokens^−½ with the β / wd clocks overcorrects ×4 tokens by about 0.6 octave. Also a findings entry.
- **Depth.** α = 1 rules: transfer d2 → d8 within ½ octave (+0.16 ± 0.16).
- **Base constants.** No engine path computes a whole-model κ. Given this replication, none should be added: the
  statistic does not transfer the base constant on these variants.

## Files

- `PREREGISTRATION.md`, `PREDICTIONS.md`: frozen.
- `predict.py`: tables. Post-registration edits, each labelled in the commit log:
  - the +f correction is zero on the SDE pairs, as for κ;
  - pass counts are printed out of all pairs;
  - κ ≤ 0 is reported as undetermined;
  - the post-hoc pairs are added.
- `results/{true,ER,kappa,curvature}.jsonl`: raw lines.
- `logs/`:
  - `predict.txt`;
  - `predictions.txt`;
  - `analyze.txt` (optima and curves);
  - `sweep_*.log`, `kappa*_run.log`, `curvature_run.log` (timings);
  - `posthoc_identity.txt`.
- Variant code: `absolute_lr_adam/common.py` (spec keys depth, head_dim, mlp, tied, batch, steps, lr_unit,
  bias_correction), `engine_arm.py` (depth-axis trace, batch / tokens ratios), `kappa.py` (`--grid`, `--curvature`).
- An independent review found two must-fix items, both fixed:
  - `lr_at`'s signature broke the frozen-feature kinds;
  - a crashed run was recorded as diverged.
- Reproduce:
  - `PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare> RESULTS_DIR=<this>/results`;
  - `python sweep.py true|ER 3 W <variants>`;
  - `python kappa.py W --grid replication ARM:V:S...`;
  - `python kappa.py W --curvature ...`;
  - `python predict.py [--predictions]`.
