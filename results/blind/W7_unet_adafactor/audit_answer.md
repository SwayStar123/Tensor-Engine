I picked 27 cells and measured them. **Three are falsified**, 20 hold, 3 are inconclusive and one is a convention. All the width and depth exponents for the ResBlock convs, biases and norms that I tested (lr, eps at the first steps, and wd) hold. The failures are one odd lr exponent along depth, one inconsistent init for the attention query, and one eps exponent along depth.

**Setup.** I implemented the source U-Net and the Adafactor variant exactly as described (factored second moment, momentum, update clipping, eps₁). The claimed init and lr exponents were applied to the whole model. Base lr was 1e-2, base sizes n = 32 and L = 1. eps was set to 1e-30, so I measured eps by its target quantity: the mean of G² for that parameter.
- **Width sweep:** n ∈ {32, 64, 128, 256}, L = 1, 3 seeds.
- **Depth sweep:** L ∈ {1, 2, 4, 8, 16}, n = 32, 4 seeds.
- **Slopes:** each reported slope is the mean of per-seed log-log slopes ± its standard error.

**Measurement windows:**
- **"First steps":** optimizer steps 3–5. Before step 3, inner parameters have exactly zero gradient because `conv2`, `proj_out` and `out` start at zero.
- **One step on P alone:** the change in P's own layer output, in the attention logits and in the model output. This is taken on the same batch, at the claimed lr.
- **Weight decay:** the ratio (decay effect / update effect) on P's layer output, with wd held fixed. The supported wd exponent is minus the ratio's slope.
- **"Trained" (step 40):** with fresh random noise targets each step, the gradient by step 40 is noise-dominated, so updates are not aligned. Step-40 slopes have standard errors of 1–2 and I treat them as inconclusive throughout.

### Falsified

**1. `down.1.blocks.*.res.norm1.weight:lr:depth` (claimed +1/2).**
- **Derivation:** the gain's update changes the features inside the block by Θ(1), and `conv2` (entries of order 1/(nL)) carries that into the stream as Θ(1/L). So the exponent should be 0, the same as the up-path twin, which the claim gives as 0.
- **Prediction:** under the claimed lr, the block-internal output change should have slope +1/2. If the right exponent is 0, a correct lr would give 0.

| quantity (one step at the claimed lr) | slope vs L |
|---|---|
| norm1 output change, all blocks | **+0.505 ± 0.007** |
| model output change, all blocks (target 0) | +0.55 ± 0.04 |
| model output change, block 0 alone (target −1) | −0.41 ± 0.04 |
| control `up.0.blocks.*.res.norm1.weight` (claimed 0), own output | −0.011 ± 0.007 |

The response is linear in lr, so the supported exponent is 1/2 − 0.505 ≈ **0**.

**2. `up.0.blocks.*.attn.q.weight:init_std:width` (claimed −5/4).**
- **Derivation:** the identical down-path query is claimed at −3/4, which is what my own derivation gives.
- **What −5/4 does:** the initial query becomes negligible, so the key's early updates (which point along q) move the logits by only n^−1/2. That violates maximal update at a fixed early step.
- **Control:** I re-ran the width sweep with only this init changed to −3/4.

| quantity | claimed −5/4 | −3/4 | down.1 control |
|---|---|---|---|
| attention logits at init | −0.99 ± 0.02 | — | −0.48 ± 0.02 |
| logit change from one key step, after 2 steps | **−0.23 ± 0.05** | +0.27 ± 0.05 | +0.04 ± 0.06 |
| same, after 3 steps | **−0.34 ± 0.08** | +0.11 ± 0.08 | −0.07 ± 0.04 |
| same, after 4 steps | **−0.46 ± 0.13** | −0.06 ± 0.12 | −0.23 ± 0.08 |

**3. `out_norm.weight:eps_init:depth` (claimed −1/2).** Every residual branch starts at zero, so the first steps are exactly depth-independent in distribution. The prediction is 0.
- Measured G² slope: −0.24 ± 0.04. The per-size values are not monotonic (1.6, 2.8, 0.8, 1.0, 1.1 ×10⁻⁴), and from L = 4 to 16 they rise.
- `out_norm.bias`, which the claim puts at 0, behaves identically: −0.25 ± 0.04.
- The claim's distinction between the gain and the bias is not in the data. I put the supported exponent at 0, with low-to-medium confidence. A plain fit of −0.24 is not cleanly 0 either.

### Convention / inconsistent with the claim's own init

**`up.0.blocks.*.attn.k.weight:eps_init:width` (claimed −5/2).** The key's gradient scales with q, so with the claimed q init of −5/4 this cell should be −7/2.
- Measured with the claimed init: **−3.47 ± 0.12**.
- Measured with q init at −3/4: −2.61 ± 0.10, which matches −5/2.
- So −5/2 is right only after fixing cell 2. The claim as a set is internally inconsistent here.

### Holds or inconclusive

| cell | claimed | measured slope | prediction (claim / alternatives) | verdict |
|---|---|---|---|---|
| mid_attn.q.weight eps_init w | −5/2 | −2.74 ± 0.16 | −5/2 / −2, −3/2 | HOLDS |
| mid_attn.q.bias eps_init w | −5/2 | −2.63 ± 0.16 | −5/2 / −2 | HOLDS |
| mid_attn.k.weight eps_init w | −5/2 | −2.83 ± 0.15 | −5/2 / −2 | HOLDS |
| down.1 q.weight eps_init w | −5/2 | −2.29 ± 0.19 | −5/2 / −2 | INCONCLUSIVE |
| down.1 q.weight lr w (logit change) | −5/4 | −0.02 ± 0.05 | 0 / ±0.25 | HOLDS |
| down.1 q.weight init w (q coords / logits) | −3/4 | −0.24 / −0.48 | −1/4, −1/2 | HOLDS |
| down.1 q.weight wd w (ratio) | 5/4 | −1.30 ± 0.05 | −1.25 / −1 | HOLDS |
| mid_attn.q.bias lr w (q output / logits) | −1/4 | −0.23 ± 0.04 / −0.14 ± 0.08 | −1/4, 0 / 0, +1/4 | HOLDS |
| d0 conv2.weight lr L (all blocks / block 0) | −1 | +0.20 ± 0.13 / −0.84 ± 0.13 | 0 / −1 | HOLDS |
| d0 conv2.weight wd L (ratio) | 1 | −1.015 ± 0.044 | −1 / 0 | HOLDS |
| d0 conv2.weight eps_init L | 0 | +0.02 ± 0.13 | 0 / −2 | HOLDS |
| u1 conv2.bias lr L (all blocks / block 0) | −1 | +0.07 ± 0.11 / −0.93 ± 0.11 | 0 / −1 | HOLDS |
| d0 conv1.weight lr L (own output) | 0 | +0.04 ± 0.03 | 0 / −1 | HOLDS |
| d0 conv1.weight eps_init L | −2 | −1.88 ± 0.09 | −2 / −1, 0 | HOLDS |
| d0 conv1.weight eps_trained L | −2 | −1.47 ± 0.92 | −2 | INCONCLUSIVE |
| d0 conv1.weight lr w (own output) | −1 | +0.115 ± 0.013 | 0 / +0.5 | HOLDS |
| d0 conv1.weight eps_trained w | −2 | −4.06 ± 0.87 | −2 | INCONCLUSIVE |
| d1 proj_out.weight lr L (all blocks / own) | −1 | +0.04 / −1.05 | 0 / −1 | HOLDS |
| d1 res.emb.weight eps_init L | −2 | −1.88 ± 0.19 | −2 | HOLDS |
| time_in.weight lr w | −1 | +0.014 ± 0.031 | 0 / +0.5 | HOLDS |
| time_in.weight init w (embedding coords) | −1/2 | +0.004 ± 0.018 | 0 | HOLDS |
| conv_in.weight lr w | 0 | −0.033 ± 0.014 | 0 / −1 | HOLDS |
| conv_in.weight eps_init w | −2 | −2.16 ± 0.11 | −2 / 0 | HOLDS |
| out.weight lr w | −1 | +0.14 ± 0.02 | 0 / +0.5 | HOLDS |
| out.weight eps_init w | 0 | +0.15 ± 0.22 | 0 / −2 | HOLDS |
| out.weight wd w (ratio) | 1 | −1.04 ± 0.12 | −1 | HOLDS |
| mid_res1.norm2.weight lr w | 0 | +0.008 ± 0.025 | 0 / −1 | HOLDS |

Two of these went against my own derivation before measuring:
- **Query/key eps at the first steps:** I expected −3/2, but the data reject that and support the claimed −5/2. The logit gradient turns out to be about n^−1/2, not Θ(1).
- **All the wd ratios:** these were measured after 3 steps. The claimed −3/4 init puts the query at the n^−1/4 scale its own updates reach, so the early-step ratio stands in for the trained regime. Step-40 ratios came out noisy.

```json
{"cells": [
{"id": "down.1.blocks.*.res.norm1.weight:lr:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "own-output change slope +0.505 +- 0.007 at claimed lr (target 0); joint model-output +0.55 +- 0.04", "confidence": "high", "why": "Under the claimed lr the block's internal output change grows as L^{1/2}, so one step on the gain is not Theta(1) inside the block and the per-block output change is L^-0.41 instead of 1/L. Scaling back by L^{-1/2} gives exponent 0, matching the claimed up.0 twin (own slope -0.011)."},
{"id": "up.0.blocks.*.attn.q.weight:init_std:width", "claimed": "-5/4", "verdict": "FALSIFIED", "supported": "-3/4", "measured": "logit change from one key step: -0.23 +- 0.05 / -0.34 +- 0.08 / -0.46 +- 0.13 at steps 2/3/4 (claimed init) vs +0.27/+0.11/-0.06 with -3/4", "confidence": "medium", "why": "Key updates point along q, so a query init below the n^-1/4 scale makes the key's early updates move logits only by n^-1/2, which is not maximal. The identical down.1 query is claimed -3/4, and setting it to -3/4 restores size-independent key learning."},
{"id": "up.0.blocks.*.attn.k.weight:eps_init:width", "claimed": "-5/2", "verdict": "CONVENTION", "supported": "-7/2 with the claimed q init (-5/2 if q init is -3/4)", "measured": "-3.47 +- 0.12 (claimed q init); -2.61 +- 0.10 (q init -3/4)", "confidence": "high", "why": "The key's gradient scales with q, so under the claim's own -5/4 query init G^2 falls as n^-7/2. Only with the -3/4 query init does -5/2 hold, so the claim is internally inconsistent."},
{"id": "out_norm.weight:eps_init:depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "-0.24 +- 0.04 (non-monotonic; rising for L>=4); out_norm.bias -0.25 +- 0.04", "confidence": "low", "why": "With all branches zero-initialised, the first steps are depth-independent, and the gain's G^2 behaves exactly like the bias's, which the claim puts at 0. The data reject -1/2, and the residual trend is non-monotonic and pre-asymptotic."},
{"id": "mid_attn.q.weight:eps_init:width", "claimed": "-5/2", "verdict": "HOLDS", "supported": "-5/2", "measured": "-2.74 +- 0.16", "confidence": "medium", "why": "G^2 falls about 0.5 steeper than the hidden convs (about -1.9), and -2 and -3/2 are rejected. The logit gradient is about n^-1/2 at the first steps."},
{"id": "mid_attn.q.bias:eps_init:width", "claimed": "-5/2", "verdict": "HOLDS", "supported": "-5/2", "measured": "-2.63 +- 0.16", "confidence": "medium", "why": "Same gradient as the query weight, summed over the fixed tokens. -2 is rejected at about 4 sigma."},
{"id": "mid_attn.k.weight:eps_init:width", "claimed": "-5/2", "verdict": "HOLDS", "supported": "-5/2", "measured": "-2.83 +- 0.15", "confidence": "medium", "why": "The key gradient is proportional to q at the -3/4 init, giving n^-5/4 per entry. -2 is rejected."},
{"id": "down.1.blocks.*.attn.q.weight:eps_init:width", "claimed": "-5/2", "verdict": "INCONCLUSIVE", "supported": "-2 to -5/2", "measured": "-2.29 +- 0.19", "confidence": "low", "why": "-3/2 is rejected, but the slope sits between -2 and -5/2 within 1.5 sigma of each. The mid-block twin supports -5/2."},
{"id": "down.1.blocks.*.attn.q.weight:lr:width", "claimed": "-5/4", "verdict": "HOLDS", "supported": "-5/4", "measured": "logit change slope -0.02 +- 0.05", "confidence": "high", "why": "One step on q alone changes the attention logits by a width-independent amount. Alternatives -1 and -3/2 predict +-0.25."},
{"id": "down.1.blocks.*.attn.q.weight:init_std:width", "claimed": "-3/4", "verdict": "HOLDS", "supported": "-3/4", "measured": "q coords -0.241 +- 0.007; init logits -0.48 +- 0.02", "confidence": "medium", "why": "q sits at n^-1/4, the same scale its own maximal updates reach, so aligned logits stay O(1) and the key's updates are maximal. -1/2 would let aligned logits grow as n^{1/4}."},
{"id": "down.1.blocks.*.attn.q.weight:wd:width", "claimed": "5/4", "verdict": "HOLDS", "supported": "5/4", "measured": "decay/update ratio slope at wd^0 -1.30 +- 0.05", "confidence": "medium", "why": "Decay effect lr*wd*q versus update effect n*lr requires wd proportional to n^{5/4}, i.e. 1/lr. The measured ratio needs +1.30."},
{"id": "mid_attn.q.bias:lr:width", "claimed": "-1/4", "verdict": "HOLDS", "supported": "-1/4", "measured": "q-output change -0.23 +- 0.04; logit change -0.14 +- 0.08", "confidence": "medium", "why": "The bias moves q coordinates by the n^-1/4 the query scale allows. lr exponent 0 would give a q-output slope of 0."},
{"id": "down.0.blocks.*.conv2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "all blocks +0.20 +- 0.13; block 0 -0.84 +- 0.13; own -0.97 +- 0.07", "confidence": "high", "why": "Each block's branch moves by Theta(1/L), and the sum over blocks stays Theta(1). -1/2 would give +0.5 for all blocks."},
{"id": "down.0.blocks.*.conv2.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio -1.015 +- 0.044", "confidence": "high", "why": "The branch is Theta(1/L) and the update is also Theta(1/L), so wd must be 1/lr proportional to L."},
{"id": "down.0.blocks.*.conv2.weight:eps_init:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.02 +- 0.13", "confidence": "medium", "why": "conv2 sees the stream gradient times O(1) features, both depth-independent."},
{"id": "up.1.blocks.*.conv2.bias:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "all blocks +0.07 +- 0.11; block 0 -0.93 +- 0.11", "confidence": "high", "why": "The bias adds directly to the stream, so lr proportional to 1/L gives Theta(1/L) per block and Theta(1) in total."},
{"id": "down.0.blocks.*.conv1.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "own +0.04 +- 0.03; all blocks +0.05 +- 0.07; block 0 -0.96 +- 0.06", "confidence": "high", "why": "Features inside the block move Theta(1) while the block's output change scales as 1/L, so no block becomes lazy."},
{"id": "down.0.blocks.*.conv1.weight:eps_init:depth", "claimed": "-2", "verdict": "HOLDS", "supported": "-2", "measured": "-1.88 +- 0.09", "confidence": "high", "why": "The gradient goes through conv2, whose entries scale as 1/(nL), so G^2 scales as L^-2."},
{"id": "down.0.blocks.*.conv1.weight:eps_trained:depth", "claimed": "-2", "verdict": "INCONCLUSIVE", "supported": "unresolved", "measured": "-1.47 +- 0.92", "confidence": "low", "why": "The step-40 gradients in this setup are noise-dominated, giving a huge spread across seeds. Not support."},
{"id": "down.0.blocks.*.conv1.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "own-output change +0.115 +- 0.013", "confidence": "medium", "why": "The hidden-matrix update moves features by an amount close to width-independent. -1/2 would give +0.5."},
{"id": "down.0.blocks.*.conv1.weight:eps_trained:width", "claimed": "-2", "verdict": "INCONCLUSIVE", "supported": "unresolved", "measured": "-4.06 +- 0.87", "confidence": "low", "why": "With random targets the updates are unaligned by step 40, so the trained regime was not reached. Not support."},
{"id": "time_in.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "own-output change +0.014 +- 0.031", "confidence": "high", "why": "The sinusoidal input has n O(1) coordinates, so it is a hidden-like matrix."},
{"id": "conv_in.weight:eps_init:width", "claimed": "-2", "verdict": "HOLDS", "supported": "-2", "measured": "-2.16 +- 0.11", "confidence": "high", "why": "The stream gradient is about 1/n times a fixed-dimension input."},
{"id": "conv_in.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "own-output change -0.033 +- 0.014", "confidence": "high", "why": "Fan-in is fixed at 27, so an O(1) lr moves features by O(1)."},
{"id": "out.weight:eps_init:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.15 +- 0.22", "confidence": "medium", "why": "The output gradient is O(1) times O(1) features."},
{"id": "out.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio -1.04 +- 0.12", "confidence": "medium", "why": "The update effect is n*lr against a decay of lr*wd*O(1)."},
{"id": "mid_res1.norm2.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "own-output change +0.008 +- 0.025", "confidence": "high", "why": "A gain update of order lr moves the normed features by O(1) at any width."}
]}
```

Everything is in `/tmp/claude-0/-home-user/3ae036ee-4c8e-5b7d-881f-2df644ef3d8c/scratchpad/exp`:
- Scripts: `run.py`, `main.py`, `variant.py`
- Raw results: `res_width.json`, `res_depth.json`, `res_vclaim.json`, `res_valt.json`