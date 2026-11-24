Still on the refereeing task: the measurement finished, and the verdict is **A on all 12 cells**.

## Derivation (the whole group is one question)

The group reduces to the scale of the backward signal at the latent, at initialisation.

- **Head outputs at init.** The heads have init std ∝ 1/n and see a LayerNorm output with Θ(1) coordinates, so mu and raw logvar are ~ n · (1/n) · n^-1/2 → n^-1/2.
- **KL gradient.** ∂KL/∂mu = mu ~ n^-1/2, and ∂KL/∂logvar = ½(e^logvar − 1) ≈ logvar/2 ~ n^-1/2.
- **Reconstruction gradient through z.** ∂recon/∂z = W_out · J_LN · (I + block) · W_dec.inp. With W_out ~ 1/n and nothing aligned at init, this is a random sum of n terms: √n · (1/n) = n^-1/2. The residual δ_recon is Θ(1).
- **So δ_mu and δ_logvar are both ~ n^-1/2 at init.** After training they are Θ(1), which is why the agreed `eps_trained` is 0 for the heads and −1 for the body.
- **logvar head.** grad = δ_logvar ⊗ h with h = Θ(1), so n^-1/2: exponent **−1/2**. The bias is the same.
- **Encoder body.** ∂L/∂h_final = W_mu^T δ_mu + W_lv^T δ_lv ~ (1/n) · n^-1/2 = n^-3/2 per coordinate. The LayerNorm Jacobians are Θ(1), and fc2/fc1 backprop preserves the scale (std n^-1/2, fan ~n). The forward factors (x, LN(h), relu) are Θ(1). So every encoder-body tensor has per-entry gradient ~ n^-3/2: exponent **−3/2**.

Internal-consistency check on the agreed context: both sides agree `encoder.mu` eps_init is −1/2, i.e. δ_mu ~ n^-1/2 at init.

- The logvar head sees the same h and a δ of the same order, so it cannot be 0.
- The body sits behind 1/n head weights, so it must be −1/2 − 1 = −3/2.
- B's values (−1 for the body, 0 for logvar) are exactly the agreed `eps_trained` values. B's `eps_init` is the trained reading, and it is inconsistent with B's own mu cell.

## Measurement

**Predictions, stated before the run:** the slope of per-entry gradient RMS vs n is −1.5 (A) or −1.0 (B) for the body, and −0.5 (A) or 0 (B) for the logvar head. At step 1 Adam's √v̂ equals |g|, so gradient RMS is the quantity eps is added to.

**Setup:**
- Source model with base init 0.02 and the agreed context exponents for init and lr.
- AdamW with base lr 1e-3, betas (0.9, 0.999), eps ≈ 0, no weight decay.
- Depth 1, batch 8, x ~ N(0, I).
- Widths 32, 64, 128, 256, 512, 1024, 2048; 8 seeds.
- Pooled log-log least-squares slope ± standard error.

| parameter | step 0 | step 1 | step 3 | step 10 | step 30 | A | B |
|---|---|---|---|---|---|---|---|
| encoder.inp.weight | −1.49±0.01 | −1.43±0.02 | −1.30±0.02 | −1.08±0.02 | −0.98±0.02 | −3/2 | −1 |
| encoder.inp.bias | −1.48±0.03 | −1.31±0.03 | −1.29±0.04 | −1.04±0.04 | −1.03±0.03 | −3/2 | −1 |
| encoder.blocks.*.norm.weight | −1.50±0.02 | −1.41±0.02 | −1.30±0.02 | −1.19±0.02 | −1.05±0.02 | −3/2 | −1 |
| encoder.blocks.*.norm.bias | −1.49±0.02 | −1.37±0.03 | −1.31±0.03 | −1.15±0.03 | −1.07±0.02 | −3/2 | −1 |
| encoder.blocks.*.fc1.weight | −1.50±0.01 | −1.43±0.02 | −1.30±0.02 | −1.12±0.02 | −1.01±0.02 | −3/2 | −1 |
| encoder.blocks.*.fc1.bias | −1.50±0.02 | −1.36±0.03 | −1.31±0.03 | −1.11±0.03 | −1.03±0.02 | −3/2 | −1 |
| encoder.blocks.*.fc2.weight | −1.49±0.02 | −1.39±0.02 | −1.31±0.02 | −1.09±0.02 | −1.03±0.02 | −3/2 | −1 |
| encoder.blocks.*.fc2.bias | −1.48±0.03 | −1.31±0.03 | −1.30±0.04 | −1.04±0.04 | −1.05±0.03 | −3/2 | −1 |
| encoder.norm.weight | −1.58±0.02 | −1.52±0.02 | −1.37±0.03 | −1.10±0.02 | −0.99±0.02 | −3/2 | −1 |
| encoder.norm.bias | −1.49±0.04 | −1.33±0.03 | −1.31±0.04 | −1.05±0.04 | −1.06±0.03 | −3/2 | −1 |
| encoder.logvar.weight | −0.48±0.02 | −0.51±0.02 | −0.37±0.03 | −0.16±0.02 | −0.04±0.02 | −1/2 | 0 |
| encoder.logvar.bias | −0.52±0.04 | −0.44±0.04 | −0.33±0.04 | −0.15±0.04 | −0.05±0.04 | −1/2 | 0 |

Controls from the agreed context reproduce in the same run:
- encoder.mu.weight: −0.51±0.02 at step 0 (agreed −1/2).
- decoder.inp.weight: −1.01±0.01 (agreed −1).
- decoder.out.weight: 0.00±0.01 (agreed 0).

**Reading the table:**
- At initialisation every disputed cell matches A; the step-0 slopes are 20–50 standard errors from B's values.
- `encoder.norm.weight` at step 0 (−1.58±0.02) is slightly steeper than −3/2. That fits a pre-asymptotic correction and matches neither claim exactly, but it is far closer to A.
- The A-scale window is short at this base lr. The slopes drift monotonically and by about step 30 sit at B's values, which are the agreed `eps_trained` exponents.
- The drift is expected: one aligned step on `decoder.out` and the heads makes δ_mu and δ_logvar Θ(1) in n, with a prefactor of order base lr. The n^-1/2 init term therefore dominates only until roughly lr · steps · √n reaches O(1).
- So B describes the scale that takes over after a few tens of steps, and A describes the scale at and immediately after initialisation. Because `eps_init` is defined as the first steps from initialisation, and the trained reading has its own cell, this is A, not CONVENTION.

**Not tested:** depth above 1, and other base learning rates. The crossover step count will move with base lr.

## Verdict

Linked group 1, judged together: **A** for all 12 cells. Each cell's fuller reasoning is in the derivation above; the JSON `why` fields are condensed.

```json
{"cells": [
{"id": "encoder.inp.weight|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.49 +- 0.01 at init (drifts to -0.98 +- 0.02 by step 30)", "why": "At init delta_mu and delta_logvar are ~n^-1/2 and reach the encoder body through 1/n head weights, so the per-entry gradient is n^-3/2. B's -1 is the trained-regime scale, which has its own cell."},
{"id": "encoder.inp.bias|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.48 +- 0.03 at init (-1.03 +- 0.03 by step 30)", "why": "The bias gradient is the stream backward signal, n^-1/2 (latent delta at init) times 1/n (head weights). The measured init slope is -3/2; -1 only appears after about 30 steps."},
{"id": "encoder.blocks.*.norm.weight|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.50 +- 0.02 at init (-1.05 +- 0.02 by step 30)", "why": "The block LayerNorm gain sees the same n^-3/2 backward signal, passed through fc2/fc1 at preserved scale, times Theta(1) forward activations. The init measurement matches A and excludes B."},
{"id": "encoder.blocks.*.norm.bias|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.49 +- 0.02 at init (-1.07 +- 0.02 by step 30)", "why": "Same backward scale as the gain: n^-1/2 latent delta times 1/n head weights. B's -1 equals the agreed eps_trained value, not the init one."},
{"id": "encoder.blocks.*.fc1.weight|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.50 +- 0.01 at init (-1.01 +- 0.02 by step 30)", "why": "The gradient is delta_pre1 (n^-3/2, after scale-preserving backprop through fc2) times the Theta(1) LayerNorm output. The measured init slope is -1.50."},
{"id": "encoder.blocks.*.fc1.bias|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.50 +- 0.02 at init (-1.03 +- 0.02 by step 30)", "why": "The bias gradient equals delta_pre1 ~ n^-3/2 at init. B's -1 requires Theta(1) latent deltas, which only hold after training."},
{"id": "encoder.blocks.*.fc2.weight|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.49 +- 0.02 at init (-1.03 +- 0.02 by step 30)", "why": "The gradient is the stream delta (n^-3/2) times the Theta(1) relu activation. The init slope matches A; the drift to -1 is the trained reading."},
{"id": "encoder.blocks.*.fc2.bias|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.48 +- 0.03 at init (-1.05 +- 0.03 by step 30)", "why": "The bias gradient is the stream delta, n^-3/2 at init. It is consistent with the agreed mu eps_init of -1/2 plus one factor of 1/n from the head weights."},
{"id": "encoder.norm.weight|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.58 +- 0.02 at init (slightly steeper than -3/2, pre-asymptotic; -0.99 +- 0.02 by step 30)", "why": "The final LayerNorm gain's gradient is W_head^T delta (n^-1 times n^-1/2) times the Theta(1) normalised stream. The init slope is near -3/2 and far from -1."},
{"id": "encoder.norm.bias|eps_init|width", "verdict": "A", "correct": "-3/2", "confidence": "high", "measured": "-1.49 +- 0.04 at init (-1.06 +- 0.03 by step 30)", "why": "The gradient is W_mu^T delta_mu + W_lv^T delta_lv ~ n^-3/2 at init. B's -1 is the agreed eps_trained value."},
{"id": "encoder.logvar.weight|eps_init|width", "verdict": "A", "correct": "-1/2", "confidence": "high", "measured": "-0.48 +- 0.02 at init (-0.04 +- 0.02 by step 30)", "why": "delta_logvar at init is (e^logvar - 1)/2 plus the unaligned decoder term, both ~n^-1/2, times Theta(1) h. This matches the agreed mu head eps_init of -1/2, measured at -0.51 in the same run."},
{"id": "encoder.logvar.bias|eps_init|width", "verdict": "A", "correct": "-1/2", "confidence": "high", "measured": "-0.52 +- 0.04 at init (-0.05 +- 0.04 by step 30)", "why": "The bias gradient is delta_logvar ~ n^-1/2 at init, since logvar and the decoder Jacobian both vanish as n^-1/2. B's 0 is the trained-regime value."}
]}
```
