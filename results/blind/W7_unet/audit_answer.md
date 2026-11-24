# Falsification test: diffusion U-Net width/depth exponents

Three cells are wrong, and each is an outlier against its own siblings. The cells I tested apart from those either hold or are a defensible convention.

- **`mid_res2.emb.weight|init_std|width`** is claimed 0 but should be -1/2. With the claimed init, the FiLM scale/shift grow as n^+0.53.
- **`down.1.blocks.*.res.conv2.weight|lr|depth`** is claimed -1/2 but should be -1. With the claimed lr, each block's step changes the stream by L^-0.5 instead of 1/L.
- **`down.0.blocks.*.conv1.bias|eps_trained|width`** is claimed -1/2 but should be -1. Measured: n^-1.02±0.03.

## Setup

- **Model and sizes:** the source model with the claimed scalings applied to every parameter. Base sizes are width 32, depth 1, and base inits are the source's 1/sqrt(fan_in at base).
- **Optimizer:** AdamW written out by hand with the exact update rule, base lr 3e-3 for every tensor, and eps 1e-30, so that sqrt(v̂), the quantity eps is added to, can be measured directly.
- **Data:** smoothed Gaussian images with the cosine noise schedule.
- **Sweeps:** width 32–512 at L=1 (init-only checks up to 1024), and depth 1–16 at n=32. Four seeds each (three for the FiLM alternative).
- **Slopes:** fitted on log-log with all seeds pooled; ± is the standard error.

**Measurements:**
- **Init coordinate scales:** RMS of activations and attention logits at initialisation.
- **One-step effect:** the change in the layer's own output, the attention logits and the model output caused by one AdamW step on P alone, taken after 40 training steps.
- **Decay vs update:** the effect of the decay step (`lr·wd·P`) on the layer's output, divided by the effect of the update step, with base wd = 1.
- **Eps quantity:** RMS of sqrt(v̂) at steps 3–6 (`eps_init`) and at steps 40 and 80 (`eps_trained`).
- **Stability:** losses stayed finite and flat across all sizes.

Scripts and raw JSON are in `/tmp/claude-0/-home-user/520b305f-b02e-5c79-b997-2c87c2b480ea/scratchpad/exp/`.

## The falsified cells

### 1. `mid_res2.emb.weight|init_std|width` (claimed 0)

**Derivation:** this layer's input is SiLU of the 4n-dimensional time embedding, with O(1) entries. The outputs s and b stay Θ(1) only if the init std goes as n^-1/2, as it does for every other `emb.weight` in the claim.

**Prediction:** under the claim, s and b grow with slope +1/2. Under -1/2 the slope is 0.

| scale of mid_res2's FiLM output (s, b) | claimed 0 | alternative -1/2 |
|---|---|---|
| at init, n = 32…1024 | **+0.526 ± 0.011** (RMS 0.19 → 1.18) | +0.026 ± 0.011 |
| after 40 steps, n = 32…512 | **+0.24 ± 0.03** (0.78 → 1.53) | -0.04 ± 0.04 |
| decay/update ratio (this tensor) | +0.29 / -0.06 → drifting | flat |

**Knock-on effect:** under the claim, this oversized weight also dominates the gradient reaching the time embedding (per-block breakdown: `mid_res2` gives n^-0.33, the other seven blocks about n^-0.93). As a result, sqrt(v̂) of `time_in.weight` and `time_out.weight` falls only as n^-0.66 to n^-0.72 over the first steps. With the init corrected, both fall as -0.93±0.05, so their claimed eps_init of -1 is correct.

### 2. `down.1.blocks.*.res.conv2.weight|lr|depth` (claimed -1/2)

**Derivation:** this weight is zero-initialised, so the block's whole contribution to the residual stream is built from its updates. Under Adam, one step changes the block output by about lr·n. For a Θ(1/L) contribution, lr must scale as 1/(nL). That gives depth exponent -1, the same as every sibling `conv2` and `proj_out`.

**Prediction:** under the claim, the per-block change goes as L^-1/2. Under the alternative it goes as L^-1.

| one step on this tensor alone, L = 1…16 | claimed L^-1/2 | alternative L^-1 |
|---|---|---|
| change of the block's conv2 output | **-0.51 ± 0.09** | — |
| change of the model output | -0.43 ± 0.14 | **-1.00 ± 0.11** |
| decay/update ratio (wd exponent 1 as claimed) | **+0.47 ± 0.11** | +0.00 ± 0.11 |
| sqrt(v̂) of `down.1…res.conv1.bias` (claimed -1) | -0.59 ± 0.05 | -1.01 ± 0.05 |

For comparison, the siblings under the claim scale as -0.90 (`down.0…conv2`) and -1.01 (`up.0…res.conv2`). The total function change per step drifts as +0.12±0.06 under the claim and +0.01±0.08 with the alternative.

The claim's own wd exponent for this tensor, +1, is consistent with an lr of L^-1, not with its L^-1/2. That is further evidence the lr cell is the error.

### 3. `down.0.blocks.*.conv1.bias|eps_trained|width` (claimed -1/2)

**Derivation:** the bias gradient is the sum over batch and pixels of the gradient at that hidden layer, which is Θ(1/n) in the feature-learning regime. GroupNorm removes only the group mean, which does not change the scale. So the exponent is -1, the same as `eps_init` and the `up.1` sibling.

**Prediction:** -1/2 under the claim, -1 under the derivation.

| sqrt(v̂) of the bias, n = 32…512 | step 4 | step 40 | step 80 |
|---|---|---|---|
| `down.0.blocks.0.conv1.bias` | -0.95 ± 0.08 | **-1.02 ± 0.03** | -0.98 ± 0.02 |
| `up.1.blocks.0.conv1.bias` (sibling, claimed -1) | -0.96 ± 0.07 | -0.94 ± 0.03 | -0.93 ± 0.03 |

## Attention q/k: a defensible convention

With the 1/sqrt(head_dim) scale fixed and no extra multipliers, a trained query that has aligned with the keys gives logit ≈ sqrt(n)·|q|·|k|. Keeping that O(1) only requires the q and k coordinate exponents to sum to -1/2. The claim picks the symmetric member of that family (-1/4 each), which gives init -3/4, lr -5/4, bias lr -1/4 and wd +5/4. Another split, for example q at 0 and k at -1/2, is equally valid and gives different cell values.

The standard muP reading (init -1/2, lr -1) breaks the stability criterion:

| measured over width | claim (-3/4, -5/4) | standard (-1/2, -1) |
|---|---|---|
| logits at init | -0.493 ± 0.004 (predicted -1/2) | +0.007 ± 0.004 |
| change in logits from one step on `q.weight` | -0.21 ± 0.04 (predicted 0) | **+0.29 ± 0.04** (predicted +1/2) |
| change in logits from one step on `q.bias` | -0.26 ± 0.07 | +0.31 ± 0.07 |
| change in q from one step on `q.weight` | -0.35 ± 0.02 (predicted -1/4) | -0.08 ± 0.02 |
| largest logit after 40 steps | -0.28 to -0.38 | **+0.14 to +0.17** (growing) |
| decay/update ratio for `q.weight` | +0.11 ± 0.03 | +0.09 ± 0.03 |

The two settings differ by 0.50 in the logit-change slope, exactly as theory predicts. Both sit about 0.2 below their asymptotic values, which is what partial alignment after 40 steps would do. So the measurements support the family; they do not prove the symmetric member is the only correct one.

## Cells that hold (slope ± SE, then what the claim predicts and the nearest alternative)

- **Width:**
  - `time_in.weight` init (time-embedding RMS) +0.015±0.007 (predicted 0); lr, own-layer change -0.08±0.04 (0 vs -1/2); wd ratio +0.08±0.04 (0).
  - `conv_in.weight` lr -0.04±0.02 (0 vs -1); eps_trained -1.000±0.005.
  - `out.weight` lr +0.06±0.06; wd ratio -0.03±0.06; eps_init +0.003±0.019 (0).
  - `down.0…conv1.weight` lr -0.007±0.026; `down.0…norm2.weight` lr +0.001±0.028.
- **Depth:**
  - `down.0…conv2.weight` lr -0.90±0.08 (-1 vs -1/2); its wd ratio -0.05±0.06; its eps_init +0.02±0.03 (0 vs -1).
  - `up.1…conv2.bias` lr -1.04±0.05.
  - `down.0…conv1.weight` lr +0.06±0.03 on its own output, so the block stays feature-learning; the model output changes as -0.71, roughly 1/L.
  - `down.0…conv1.weight` eps_trained -0.94±0.03; `norm1.weight` eps_trained -0.96±0.03; `down.0…conv1.bias` eps_trained -0.94±0.03.

**Caveats:**
- At 40 steps, block-internal width updates reach the model output at -0.26 to -0.47 (via conv2 and the output conv, which have not fully aligned yet). I did not count that against any cell.
- The wd verdicts assume each tensor's lr is correct.

```json
{"cells": [
{"id": "mid_res2.emb.weight|init_std|width", "claimed": "0", "verdict": "FALSIFIED", "supported": "-1/2", "measured": "FiLM s,b RMS at init +0.526 +- 0.011 (alt -1/2: +0.026 +- 0.011); trained +0.24 +- 0.03", "confidence": "high", "why": "The input is 4n O(1) coordinates, so an n-independent init std makes the FiLM scale/shift grow as sqrt(n) (0.19 to 1.18 from n=32 to 1024), breaking stability. Every sibling emb.weight is -1/2, and -1/2 measures flat."},
{"id": "down.1.blocks.*.res.conv2.weight|lr|depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "per-block conv2-output change -0.51 +- 0.09 under claim; model-output change -1.00 +- 0.11 with L^-1", "confidence": "high", "why": "A zero-init residual output under Adam changes the stream by about lr*n per step, so Theta(1/L) per block needs lr ~ 1/(nL); the claim's lr gives L^-1/2 per block. Siblings measure -0.90 and -1.01, and the claim's own wd exponent +1 matches lr L^-1."},
{"id": "down.1.blocks.*.res.conv2.weight|wd|depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio +0.00 +- 0.11 with lr L^-1 (+0.47 +- 0.11 with the claim's L^-1/2 lr)", "confidence": "medium", "why": "With the correct lr L^-1, lr*wd stays fixed and decay balances the update at every depth. The imbalance seen with the full claim comes from its falsified lr cell, not this one."},
{"id": "down.0.blocks.*.conv1.bias|eps_trained|width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "-1.018 +- 0.025 (step 40), -0.98 +- 0.02 (step 80)", "confidence": "high", "why": "The bias gradient is a sum over batch and pixels of the Theta(1/n) hidden-layer gradient; GroupNorm does not change that scale. The measured sqrt(v) scales as 1/n, like its up.1 sibling (-0.94) and its own eps_init (-0.95)."},
{"id": "down.0.blocks.*.conv1.bias|eps_trained|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.944 +- 0.028", "confidence": "high", "why": "Gradients inside a block pass back through conv2, whose entries scale as 1/(nL), giving 1/L. The alternative of 0 is excluded."},
{"id": "down.1.blocks.*.attn.q.weight|init_std|width", "claimed": "-3/4", "verdict": "CONVENTION", "supported": "-3/4 (symmetric member of the family q-exp + k-exp = -1/2; e.g. q -1/2, k -1 is equally valid)", "measured": "init logits -0.493 +- 0.004 (standard -1/2 init: +0.007 +- 0.004)", "confidence": "medium", "why": "With a fixed 1/sqrt(head_dim) scale, aligned trained logits need the q and k coordinate exponents to sum to -1/2; the symmetric split gives -3/4. The standard muP reading (-1/2) lets the largest trained logit grow (+0.15 +- 0.05) and the per-step logit change grow (+0.29), violating stability."},
{"id": "down.1.blocks.*.attn.q.weight|lr|width", "claimed": "-5/4", "verdict": "CONVENTION", "supported": "-5/4 under the symmetric split (general: q-exp - 1)", "measured": "per-step logit change -0.21 +- 0.04 (standard lr -1: +0.29 +- 0.04); per-step q change -0.35 +- 0.02", "confidence": "medium", "why": "Both settings sit about 0.2 below their aligned-regime predictions (0 and +1/2), consistent with incomplete alignment after 40 steps, and they differ by exactly the predicted 0.5. The exponent depends on how the q/k split is chosen."},
{"id": "mid_attn.q.bias|lr|width", "claimed": "-1/4", "verdict": "CONVENTION", "supported": "-1/4 under the symmetric split", "measured": "per-step logit change -0.26 +- 0.07 (bias lr 0: +0.31 +- 0.07)", "confidence": "medium", "why": "The bias update sets the q coordinate scale, which must match the chosen q exponent of the split. Same family and same alignment lag as q.weight."},
{"id": "mid_attn.q.weight|wd|width", "claimed": "5/4", "verdict": "HOLDS", "supported": "5/4 (= -lr exponent; follows the split)", "measured": "decay/update ratio +0.11 +- 0.03", "confidence": "medium", "why": "Decay and update both act on q, which scales the same way under the claimed scaling, so wd must equal minus the lr exponent; wd 1 or 3/2 would give ratio slopes of about -0.15 or +0.35. A small residual drift of +0.1 also appears under the standard setting."},
{"id": "down.0.blocks.*.conv2.weight|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "conv2-output change -0.90 +- 0.08; model-output change -0.85 +- 0.09", "confidence": "high", "why": "Gives the required Theta(1/L) per-block change; an L^-1/2 lr gives -0.5 (seen in down.1)."},
{"id": "down.0.blocks.*.conv2.weight|wd|depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio -0.05 +- 0.06", "confidence": "high", "why": "lr*wd is depth-independent, so decay tracks the 1/L update; wd exponent 1/2 would give a ratio slope near -0.5."},
{"id": "up.1.blocks.*.conv2.bias|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.04 +- 0.05 (own output), -1.11 +- 0.10 (model output)", "confidence": "high", "why": "The bias is added straight to the stream, so lr must be 1/L. The alternative 0 is excluded."},
{"id": "down.0.blocks.*.conv1.weight|lr|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.06 +- 0.03 (conv1 output); -0.71 +- 0.08 (model output)", "confidence": "high", "why": "Features inside the block keep changing at Theta(1), so the block is not lazy, while its effect on the output is about 1/L through conv2. An lr of L^-1 would make the block lazy."},
{"id": "down.0.blocks.*.conv1.weight|eps_trained|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.941 +- 0.026 (eps_init step 4: -0.975 +- 0.028)", "confidence": "high", "why": "The block-internal gradient is suppressed by conv2's 1/(nL) entries. Clearly separated from 0."},
{"id": "down.0.blocks.*.conv2.weight|eps_init|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.023 +- 0.028", "confidence": "high", "why": "The gradient is the stream gradient times activations inside the block, both independent of depth. The alternative -1 is excluded."},
{"id": "down.0.blocks.*.norm1.weight|eps_trained|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.960 +- 0.025", "confidence": "high", "why": "Inside a repeated block, so the gradient is suppressed by 1/L as for conv1. Separated from 0."},
{"id": "out.weight|eps_init|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.003 +- 0.019", "confidence": "high", "why": "The gradient is the O(1) MSE residual times O(1) features, so it does not depend on width. The alternative -1 is excluded."},
{"id": "out.weight|lr|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "+0.06 +- 0.06 (change of prediction)", "confidence": "high", "why": "Fan-in 9n under Adam needs lr 1/n for an O(1) output change; lr 0 would give +1."},
{"id": "out.weight|wd|width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio -0.03 +- 0.06", "confidence": "high", "why": "lr*wd is constant, so decay of the trained output map tracks the update; wd 0 would give -1."},
{"id": "conv_in.weight|lr|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.043 +- 0.022", "confidence": "high", "why": "Fixed fan-in of 27 means an O(1) lr changes each output channel by O(1); a hidden-layer lr of 1/n would give -1."},
{"id": "conv_in.weight|eps_trained|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.000 +- 0.005", "confidence": "high", "why": "The gradient is the Theta(1/n) hidden gradient times fixed pixel inputs."},
{"id": "time_in.weight|init_std|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "time-embedding RMS +0.015 +- 0.007", "confidence": "high", "why": "The n sinusoid features have O(1) entries, so 1/sqrt(n) keeps the embedding at Theta(1); 0 would give +1/2."},
{"id": "time_in.weight|lr|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.075 +- 0.042", "confidence": "high", "why": "Hidden-like fan-in n, so a 1/n Adam lr gives an O(1) change; -1/2 would give +1/2."},
{"id": "time_in.weight|wd|width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio +0.077 +- 0.042", "confidence": "high", "why": "lr*wd is constant, so decay and update move the time embedding by the same order at every width."},
{"id": "time_in.weight|eps_init|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.935 +- 0.048 at step 4 with mid_res2.emb init fixed; -0.68 +- 0.05 under the full claim", "confidence": "medium", "why": "The shallow slope under the full claim comes entirely from the oversized mid_res2.emb weight (that block's contribution scales as -0.33; the other seven as about -0.93). With that init corrected the exponent is -1."},
{"id": "down.0.blocks.*.norm2.weight|lr|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.001 +- 0.028", "confidence": "high", "why": "A gain on normalised activations changes them by about lr, so an O(1) lr is maximal; -1 is excluded."},
{"id": "down.0.blocks.*.conv1.weight|lr|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.007 +- 0.026", "confidence": "high", "why": "A standard hidden conv with fan-in 9n; the conv1 output changes at an n-independent Theta(1) rate."}
]}
```
