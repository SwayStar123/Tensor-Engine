# Engine rules × one model-level κ: does it transfer the base lr across width and structure?

Validation only. κ is an init statistic. The sweeps are the truth they are checked against, and nothing is fitted.
No engine code was changed.

**Setup.**
- Everything is as in `research/absolute_lr_adam/REPORT.md`: Llama width 128, depth 4, char-level TinyShakespeare,
  AdamW (0.9, 0.95), 400 steps, batch 16, CPU.
- The optima are parabola vertices of the 3-seed sweeps (`absolute_lr_adam/analyze.py`). Each ± is the root-sum-square
  of the per-seed SEs of the two optima and of the κ ratio.
- Arms:
  - *global*: PyTorch init, one lr (`true.jsonl`).
  - *engine*: engine init and per-group rules at the target's sizes, one base c (`ER.jsonl`).
- New runs:
  - ER seed 3 for every variant (the earlier ER rows had 2 seeds);
  - ER kda;
  - true and ER for the padding controls;
  - κ for 15 variants × 2 arms × 3 seeds.

**Answer.**
- **Engine exponents × one κ_model, with κ the first-step loss rate at the source's operating lr:**
  - Passes 11 of the 12 pairs, including dense→GDN, dense→KDA and GDN→KDA. The rms error is 0.31 octave.
  - It fails only `dense_out8`, by −0.81 (−0.94 with the logit κ). The theory predicts this
    failure in sign and bound (§1, failure 2).
- **With the logit-rms κ it passes 9/12.** It also fails both width-32 pairs, because that κ double-counts the width
  shift the engine rules already absorb.
- **κ alone (one global lr × 1/κ_loss) does as well on this set:** 11/12, rms 0.36.
  - At these sizes the engine's exponents add no accuracy over measuring κ on the target.
  - What they add is a per-group split that κ cannot give. That split is not tested here.

## 1. Definition and theory

**κ_model (`absolute_lr_adam/kappa.py`).**
- Take the arm's init θ₀ and per-group ratios r_g, so lr_g = c·r_g.
- Δ_b(c) is one AdamW step of the run's optimizer from θ₀ on training minibatch b.
- κ_model(c) = E_b ‖ẑ(θ₀+Δ_b(c)) − ẑ(θ₀)‖_rms / c, where:
  - ẑ are logits on a fixed held-out probe (64 validation windows), centred over classes;
  - E_b is the mean over 8 minibatches;
  - everything is computed in float64.
- **κ_loss(c)** = E_b [L(θ₀) − L(θ₀+Δ_b(c))] / c on the same probe. It is the rate along the loss-relevant output
  direction: the "aligned" rate of the engine's own `KAPPA_AT_INIT`.
- Both are read at the **source's operating base** c_op (its measured optimum), as a finite step.
- **Predictor:** lr_g(B) = r_g(B) · c*_A · κ_A(c_op)/κ_B(c_op).
- **Stated assumption (not derived):** the finite step at c_op, not the tangent c → 0, is the rate that sets the base
  constant. The tangent is ill-conditioned in delta-rule mixers (P132 referee, `cl-verify-p132`). It is reproduced
  here, in float64 (`logs/convergence.txt`, engine arm):
  - At c = 2⁻¹⁶ the batch-to-batch CV is 13–27% in gdn / kda / gdn_bias2 / gdn_bias8 / gdn_w32, against ≤ 3% in dense.
  - The seed-to-seed sd of log₂ κ_tangent is 0.33–0.90 octave there, against ≤ 0.10 at c_op.
  - Tangent / finite κ is 1.8–3.8 for the delta models and 1.0–1.5 for dense.
- One definition is used for every model, so cross-architecture ratios compare like with like.

**Why 1/κ_model would set the base constant.**
- Theorem S (`docs/research/cross_arch_conversion.md` §1, at `1e2997a3`): in model (Q) a group's optimal output rate
  ρ* is a data statistic and ρ = κ·c, so c* = ρ*/κ.
- Suppose A → B acts on **every** group through one common Jacobian factor s, with exposure and residual share
  unchanged. Then every κ_h, and the summed step, scale by s. B's loss surface in c is A's at c·s, so
  c*_B = c*_A · κ_A/κ_B exactly: "a common s is one global scalar".
- The engine's rules carry the exponents along the axes it models (width, depth, batch, duration). At fixed rule
  ratios the remaining freedom is one scalar, and κ_model is the init statistic that measures it.
- ρ in Theorem S is the rate along the loss gradient. κ_loss measures that component. The logit rms also counts the
  unaligned (noise) part of the sign-like first step, which grows with the number of coordinates. It need not track
  ρ, and failure 4 below is the case where it doesn't.

**When it should fail.**
1. **Not a common rescale.** κ_model is the norm of the summed step, so groups weigh by their output movement at
   init. res4 (block outputs ×¼, embedding and head untouched) is heterogeneous. It passes because the blocks
   dominate the output movement.
2. **A constraint outside output space: out8.** Logits ×⅛ is a common Jacobian rescale *at the output*, so (Q) says
   +3 octaves.
   - Adam normalises every gradient, so the hidden updates per unit c do not change. At 8× the lr the features move
     8× more per step.
   - With feature learning, the optimum balances the output rate (which wants +3) against internal feature
     stability (which wants 0). The true shift therefore lies strictly between 0 and 3, and any output-read κ
     overshoots.
   - Measured: +1.79 (global) and +2.09 (engine), against κ predictions of +2.85 to +3.03. The error is −0.8 to −1.2.
   - This is (Q)'s linear-response premise failing, not a measurement error. Neither the logit nor the loss rate can
     see it.
3. **Mass, not Jacobian (ffn4, new components).** Theorem S's residual-share factor ρ_h^{1/(α+1)} is a data
   statistic that κ does not carry (Theorem I). ffn4 nonetheless passes: the extra first-step loss rate of the wider
   FFN tracks most of the shift (engine arm: −0.39 predicted vs −0.60).
4. **Directions that stop mattering (the negative control).**
   - The first Adam step moves every coordinate by c·r_g, whatever its SNR or its useful lifetime.
   - Padded classes that never occur are pushed down within a few steps. They change κ, but should not change the
     rate that matters over 400 steps.
   - Hence `dense_pad8` / `dense_pad64` (vocabulary 65 → 520 / 4160).
5. **Regime / exponent change.** If B moves a group to another noise or clock regime, the exponents themselves
   change, and no scalar can fix that. Not exercised here.

## 2. Results (3 seeds everywhere; pass = |error| ≤ ½ octave)

**Error of each predictor** = measured shift of the optimal base constant in the predictor's own parameterization
(variant − reference); 0 means the reference's constant transfers. κ columns use **κ_loss at c_op**
(`logs/predict_kappaloss.txt`, raw lines verbatim):

| variant | ref | one global lr | engine rules | κ_model alone | rules × κ_model |
|---|---|---|---|---|---|
| dense_w32 | dense | +1.96 ± 0.12 ✗ | -0.05 ± 0.08 ✓ | -0.14 ± 0.13 ✓ | +0.15 ± 0.13 ✓ |
| dense_out8 | dense | +1.79 ± 0.08 ✗ | +2.09 ± 0.22 ✗ | -1.07 ± 0.08 ✗ | -0.81 ± 0.23 ✗ |
| dense_res4 | dense | +1.01 ± 0.16 ✗ | +1.09 ± 0.12 ✗ | -0.08 ± 0.16 ✓ | -0.06 ± 0.12 ✓ |
| dense_ffn4 | dense | -0.58 ± 0.06 ✗ | -0.60 ± 0.17 ✗ | -0.17 ± 0.07 ✓ | -0.20 ± 0.19 ✓ |
| dense_noqk | dense | +0.02 ± 0.07 ✓ | -0.04 ± 0.17 ✓ | +0.01 ± 0.07 ✓ | -0.04 ± 0.17 ✓ |
| gdn_w32 | gdn | +2.57 ± 0.11 ✗ | +0.36 ± 0.21 ✓ | +0.14 ± 0.15 ✓ | +0.48 ± 0.22 ✓ |
| gdn_res4 | gdn | +0.97 ± 0.34 ✗ | +0.71 ± 0.27 ✗ | +0.07 ± 0.34 ✓ | -0.13 ± 0.27 ✓ |
| gdn_bias2 | gdn | +0.58 ± 0.25 ✗ | +0.31 ± 0.21 ✓ | +0.26 ± 0.25 ✓ | +0.05 ± 0.21 ✓ |
| gdn_bias8 | gdn | +0.29 ± 0.11 ✓ | -0.23 ± 0.20 ✓ | +0.30 ± 0.11 ✓ | -0.22 ± 0.20 ✓ |
| gdn | dense | -0.09 ± 0.11 ✓ | +0.28 ± 0.19 ✓ | -0.31 ± 0.11 ✓ | -0.00 ± 0.21 ✓ |
| kda | dense | +0.24 ± 0.14 ✓ | +0.12 ± 0.25 ✓ | -0.05 ± 0.15 ✓ | -0.23 ± 0.25 ✓ |
| kda | gdn | +0.33 ± 0.17 ✓ | -0.16 ± 0.30 ✓ | +0.27 ± 0.17 ✓ | -0.22 ± 0.31 ✓ |
| *dense_pad8 (control)* | dense | +0.26 ± 0.09 ✓ | -0.24 ± 0.24 ✓ | +0.64 ± 0.09 ✗ | +0.16 ± 0.25 ✓ |
| *dense_pad64 (control)* | dense | +0.35 ± 0.18 ✓ | -0.24 ± 0.17 ✓ | +0.84 ± 0.19 ✗ | +0.12 ± 0.17 ✓ |

```
global       pass 5/12, on shifts > 1/2 octave 0/7; rms error 1.17
rules        pass 8/12, on shifts > 1/2 octave 0/4; rms error 0.75
kappa        pass 11/12, on shifts > 1/2 octave 6/7; rms error 0.36; shuffled-prediction pass rate 0.33 vs 0.92, p = 5.0e-05 (20000 shuffles)
rules*kappa  pass 11/12, on shifts > 1/2 octave 3/4; rms error 0.31; shuffled-prediction pass rate 0.52 vs 0.92, p = 1.0e-04 (20000 shuffles)
```

**The measured shifts and κ predictions behind it** (`logs/predict_kappaloss.txt`, first table).
- The optima themselves:
  - global-arm (true) shifts are unchanged from `absolute_lr_adam`;
  - ER shifts now have 3 seeds: out8 +2.09, res4 +1.09, ffn4 −0.60, gdn_res4 +0.71 (was +0.35 with 2).
- κ_loss predictions at c_op, global / engine arm:

  | variant | prediction |
  |---|---|
  | w32 | +2.10 / −0.20 |
  | out8 | +2.85 / +2.90 |
  | res4 | +1.09 / +1.15 |
  | ffn4 | −0.40 / −0.39 |
  | gdn_w32 | +2.42 / −0.12 |
  | gdn_res4 | +0.90 / +0.84 |
  | gdn_bias2 | +0.32 / +0.27 |
  | gdn vs dense | +0.23 / +0.28 |
  | kda vs dense | +0.29 / +0.35 |
  | kda vs gdn | +0.06 / +0.06 |
  | pad8 | −0.38 / −0.41 |
  | pad64 | −0.48 / −0.36 |

**Same table with the logit-rms κ** (`logs/predict_kappa.txt`):
- κ alone passes 10/12. It fails out8 (−1.23) and gdn_w32 (+0.60).
- rules × κ passes 9/12, rms 0.47. It fails out8 (−0.94), dense_w32 (+0.61) and gdn_w32 (+1.02).
- The engine-arm logit κ rises 0.65 octave at width 32, where the ER optimum does not move (−0.05 / +0.36). Under
  μP rules the loss rate is width-stable (−0.20 / −0.12), but the logit rms carries the unaligned part, which is not
  (§1).
- The controls fire on rules × κ (pad8 −0.71, pad64 −0.90) and not on κ alone (−0.27, −0.30).

**Tangent κ (c = 2⁻²⁴)** (`logs/predict_kappalimit.txt`, `logs/predict_kappalosslimit.txt`):
- Logit: 6/12 for both κ predictors. The failures are gdn_res4 (−1.34), gdn_bias2 (+1.07), gdn vs dense (+0.78) and
  the width pairs, with SEs up to 0.88 from the seed scatter.
- Loss: 10/12.
- The finite-step assumption is what makes the delta mixers usable.

**Definitions.**
- Both κ definitions were written into `kappa.py` before any result. Choosing κ_loss as the headline came after seeing
  both, so it is a 1-of-2 selection.
- It is also the definition Theorem S's ρ and the engine's `KAPPA_AT_INIT` ("aligned") name.

## 3. Calibration: can the comparison fail?

- **Designed negative control (padding).** The optimum stays within ½ octave in both arms:
  - pad8 +0.26 / −0.24, pad64 +0.35 / −0.24;
  - κ moves 0.4–0.65 octave.
  - It fires on κ_loss-alone (+0.64, +0.84 ✗) and on logit rules × κ (−0.71, −0.90 ✗).
  - It **does not** fire on the headline predictor (+0.16, +0.12). There the engine-arm optimum itself moved −0.24,
    in κ's direction, and κ_engine predicted −0.41 / −0.36.
  - So the control shows the comparison can fail, but not that the headline predictor fails on it. Its κ change is
    also too small (≤ 0.65) to be a hard test.
- **A predicted failure that does fire.** out8 fails every κ predictor and definition, in the predicted direction
  (overshoot) and inside the predicted bound (0 < truth < 3).
- **Shuffled predictions** (each pair given another pair's κ prediction, 20 000 shuffles):
  - pass rate 0.33 (κ alone) and 0.52 (rules × κ), against 0.92 for both;
  - p = 5·10⁻⁵ (κ alone) and 10⁻⁴ (rules × κ) from 20 000 shuffles. The pairs share references (dense in 5–6 pairs), so
    the effective n is smaller than 12, and with heterogeneous shift sizes this null is weak.
  - So ½ octave is not a window wide enough to pass anything. With 12 pairs, many of them small shifts, an
    uninformed predictor still passes about half.
- **Measurement noise.** At c_op κ's batch CV is ≤ 3% and its seed sd is ≤ 0.10 octave. The κ ratios' SE (≤ 0.10)
  is below the optima's SE (0.1–0.3).

**Caveats on the measurement (from an independent code review).**
- κ is read at the peak base c, not at the run's warmup step (c/8 at step 1).
- Both κs are read at the *source's* optimum, so a large predicted shift is first-order. w32's κ_loss predicts +2.10
  against a measured +1.96, so this does not matter here. A fixed-point iteration on c would remove it.
- The SEs combine the optimum and κ-ratio SEs as independent, but the seeds share inits. The shift uses the
  seed-mean curve's vertex, while its SE comes from the per-seed vertices.
- The κ grid has 35 points for engine-dense seed 1 and 18 elsewhere. κ is flat near c_op, so this is negligible.

## 4. Where it fails, and what is left

- **Output-only rescalings (out8):** −0.8 to −1.2 octave, from feature learning outside (Q). A whole-model rate read
  at the output cannot fix this. A κ for the internal feature rate would be needed, as a second statistic and a
  stated rule for combining the two; none is derived here.
- **The logit-rms κ with engine rules across width:** it double-counts width. Use the aligned (loss) rate.
- **The tangent κ in delta mixers:** unusable, as P132 found. The finite step at c_op is an assumption.
- **Not tested:**
  - depth, batch and duration transfer, where the engine's exponents, not κ, would have to do the work;
  - per-group (rather than base) constants;
  - whether c_op taken from the source matters (the source optima here are within 0.4 octave of each other).
- **Engine (report only, no change made).**
  - The engine's `KAPPA_AT_INIT` refuses the delta mixers (L2 normalise) and width 32, so it cannot produce this
    predictor's κ.
  - The predictor needs the whole-model aligned rate at a finite step, read numerically on the target at init.
    The engine has no such reading.

**Cost.** One κ at c_op is 8 AdamW steps plus 9 probe forwards: about 5 s dense and about 20 s hybrid, single thread.
The full 18-point grid used here took 2–15 min per (arm, variant, seed). A 3-seed sweep costs about 600–1200 s.

## Files

- **Scripts:**
  - `absolute_lr_adam/kappa.py`: κ readings, driver;
  - `predict.py`: the tables;
  - `absolute_lr_adam/common.py`: the `vocab` spec and the pad variants;
  - `absolute_lr_adam/engine_arm.py`: traces with the variant's vocab.
- **Data:**
  - `absolute_lr_adam/results/{kappa,true,ER}.jsonl`: raw lines;
  - `logs/predict_*.txt`: the four κ readings × predictors;
  - `logs/convergence.txt`: tangent vs finite.
- **Reproduce:**
  - Environment: `PYTHONPATH=<cl-131-demos> P131_DATA=<tinyshakespeare>`.
  - Sweeps: `python sweep.py true|ER 3 W VARIANT...`, then `python jobs.py W ER:<v>:<h>:3 ...` for the seed-3 fills.
  - κ: `python kappa.py W ARM:VARIANT:SEED...`.
  - Tables: `python predict.py [--loss] [--limit]`.
