# Referee report: ViT + LayerScale, Shampoo(-1/4) / Adam

Group 1 goes to A, and group 2 goes to B on every cell except `qkv.bias:eps_trained`, where both claims are wrong (correct exponent -3/4).

## Method

- **Setup.** Source model at base init, float64, CPU. All undisputed coefficients come from the context rows. Group 2 was run twice, once with A's disputed cells and once with B's.
- **Optimizer.** Shampoo for matrices and Adam for the rest, as specified, with base lr 0.02 (matrices) and 0.003 (Adam).
- **Two deviations from the case text.** Inverse roots are refreshed every step, and eps is a fixed 1e-6 fraction of each statistic's top eigenvalue. This imposes criterion 4 by construction, so the disputed eps exponents never enter the training runs.
- **eps cells** are judged from the size of the quantity eps is added to. "Gram" below means ‖G‖²_F / 20, the typical eigenvalue of G Gᵀ under the flat-spectrum premise.
- **Fits.** Log-log slope ± standard error over seeds. "Trained" means 30 steps on 16 fixed images in batches of 4.
- **Limitation.** At base init the attention logits are small (spread 0.01–0.05), so logit blow-up is not stress-tested. Group 2 is decided by one-step effects, not by an observed instability.

## Group 1: embedding parameters, `eps_init` along depth

**Derivation.** The patch rows receive gradient only through attention, as Σ_l (γ/L)·J_l with J_l ∝ W_proj,l·W_v,l.
- At init the J_l are independent and zero-mean, so the sum scales as L^(-1/2).
- After training the J_l are coherent, so the sum is L^0 (the agreed `eps_trained`).
- The class-token row has the direct path, so it is L^0 throughout.

This gives Gram L^-1 for `patch_embed.weight` and |g| L^(-1/2) for `patch_embed.bias`. For `pos_embed`, one eigenvalue (the class row) is L^0 and the other four are L^-1.

**Predictions.** A: slopes -1, -1/2, and -1 for the patch directions of `pos_embed`. B: 0 for all.

**Measurement at init** (width 64, depths 1–64, 8 seeds):

| quantity | slope ± se |
|---|---|
| `patch_embed.weight` ‖G‖²_F | -1.017 ± 0.022 |
| `patch_embed.bias` rms g | -0.504 ± 0.010 |
| `pos_embed` top eigenvalue (class row) | -0.032 ± 0.011 |
| `pos_embed` other eigenvalues (patch rows) | -1.009 ± 0.020 |

**Drift over the first steps** (depths 1–32, 5 seeds):

| steps taken | `patch_embed.weight` Gram | `patch_embed.bias` rms g |
|---|---|---|
| 0 | -0.98 ± 0.03 | -0.50 ± 0.02 |
| 1 | -0.69 ± 0.03 | -0.36 ± 0.03 |
| 2 | -0.47 ± 0.06 | -0.26 ± 0.04 |
| 5 | -0.31 ± 0.03 | -0.13 ± 0.03 |
| 20 | -0.19 ± 0.03 | -0.12 ± 0.04 |

**Verdicts.**
- `patch_embed.weight` and `patch_embed.bias`: **A**. A's exponents hold exactly at the first step, and B's 0 is the trained value. Confidence is medium-high and not high, because the slope has already moved a third of the way to 0 after one step.
- `pos_embed`: **A**. A's declaration of an open range [-1, 0] is what was measured: the Frobenius norm and top eigenvalue are flat while 4 of 5 directions go as L^-1. A's pick of -1 is the member that keeps eps from swamping the patch rows.

## Group 2: `qkv` and `attn.proj`, width

**Derivation.** Write qkv std ∝ n^-a, qkv lr ∝ n^-b, with the 1/√d attention scale fixed.
- A Shampoo step has unit singular values, so Δ(q, k, v) coordinates ∝ lr, while init coordinates ∝ n^(1/2-a).
- Logit stability needs a ≥ 1/2 (init), a + b ≥ 1 (first order, aligned) and b ≥ 1/4 (bilinear Δq·Δk term).
- The v slice is tied to `proj` by the exact symmetry v → v/c, W_proj → c·W_proj. A `proj` output of Θ(1) forces proj std ∝ n^(a-1) and proj lr ∝ n^(a-1/2).
- A v-row step then moves the branch output coordinates by n^(a-b-1/2).
- Maximal update for both the logits (a + b = 1) and the v path (a - b = 1/2) has the unique solution a = 3/4, b = 1/4. That is B: proj std n^(-1/4), proj lr n^(+1/4).
- A (a = b = 1/2) is stable, but the fused lr leaves the v rows learning n^(-1/2) too slowly, and the trained q/k slice outgrows the v slice by n^(1/2) in spectrum. That contradicts the given "row slices comparable" premise; under B they are comparable.

The `proj` cells of A and B differ exactly by the v–proj symmetry with c = n^(1/4). The partner v slice is fused with q/k, which have no such symmetry, so the group is not EQUIVALENT. Once `qkv` init is -3/4, `proj` must be B's.

**Predictions.** Effects of one step at each side's own lr:
- B, under its own cells: slope 0 on both the logits and the branch output.
- A, under its own cells: slope 0 on the logits, and -1/2 on the branch output via the v rows.

**One-step effects, trained** (depth 1, widths 32–512, 5 seeds):

| effect of one step at the scheme's lr | under A's cells | under B's cells |
|---|---|---|
| `qkv.weight` → attention logits | -0.095 ± 0.052 | +0.021 ± 0.033 |
| `qkv.weight` v rows → branch output coords | **-0.460 ± 0.018** | -0.001 ± 0.012 |
| `qkv.bias` → attention logits | -0.077 ± 0.053 | +0.005 ± 0.043 |
| `qkv.bias` → branch output coords | **-0.485 ± 0.020** | 0.000 ± 0.038 |
| `proj.weight` → branch output coords | -0.238 ± 0.005 (pre-asymptotic) | -0.023 ± 0.008 |

- Per unit lr under B: logits +0.27 ± 0.03, v path +0.249 ± 0.012, `proj` -0.273 ± 0.008. These call for lr exponents -1/4, -1/4 and +1/4.
- Per unit lr under A: logits +0.41 ± 0.05, v path +0.04 ± 0.02. No single lr serves both slices.
- The same pattern holds at init (A v path -0.484 ± 0.013, B +0.016 ± 0.013) and at depth 3 (A -0.42 ± 0.01, B +0.017 ± 0.009).
- Init scales under B: q/k/v coordinates -0.25 ± 0.01, logit spread -0.49 ± 0.01, `proj` output +0.01 ± 0.02. Under A: 0, 0, 0.

**eps and wd quantities, measured under B's cells** (depth 1):

| quantity | init | trained | B says | A says |
|---|---|---|---|---|
| `qkv.weight` Gram | +0.56 ± 0.05 | +0.535 ± 0.08 | 1/2, 1/2 | 0, 1 |
| `proj.weight` Gram | -0.46 ± 0.05 | -0.525 ± 0.05 | -1/2, -1/2 | 0, 0 |
| `qkv.bias` g, v rows | -0.73 ± 0.04 | -0.72 ± 0.05 | -5/4, -5/4 | -1, -1/2 |
| `qkv.bias` g, q rows | -1.20 ± 0.02 (last three sizes -1.30 ± 0.03) | -0.66 ± 0.07 | | |
| `qkv.bias` g, k rows | ~1e-21 (exactly zero up to round-off) | same | | |
| wd balance `qkv.weight`, on its output coords | +0.226 ± 0.005 | +0.266 ± 0.003 | 1/4 | 0 |
| wd balance `proj.weight` | -0.272 ± 0.011 | -0.233 ± 0.002 | -1/4 | 0 |
| wd balance `qkv.bias` (1 / trained size) | n/a | +0.215 ± 0.008 (last three +0.25) | 1/4 | 1/2 |

**Verdicts.**
- **Init, lr, wd of `qkv.weight`, `qkv.bias`, `proj.weight`: B.** Under A's cells the v path fails criterion 2 with a measured slope of about -1/2.
  - This rests on reading B's n^(-1/4) q/k/v coordinates at init as allowed: v's scale is a gauge with `proj`, and vanishing initial logits are "O(1)". If criterion 1's "hidden coordinates Θ(1)" is applied literally to q/k/v, A's init is the only admissible one and the group becomes CONVENTION. I think the text supports B better, hence medium confidence.
  - The `qkv.bias` wd measurement follows lr by construction, so it is consistent with B but inconclusive on its own.
- **`qkv.weight` and `proj.weight` eps, both readings: B.** Measured +0.56 / +0.54 and -0.46 / -0.53.
- **`qkv.bias:eps_trained`: NEITHER, correct -3/4.** Derivation: δ_v coordinates are n^(-1/4)·‖γδ‖ = n^(-3/4), and the aligned q rows match. Measured -0.715 ± 0.045 at depth 1, which is 12 se from B's -5/4 and 5 se from A's -1/2. The depth-3 run is noisier (-0.54 ± 0.20): it still excludes -5/4 but not -1/2. B's -5/4 is also inconsistent with B's own weight eps of 1/2.
- **`qkv.bias:eps_init`: B, low confidence.** The v rows go as -3/4 and the q rows as -5/4, so the true statement is an open range [-5/4, -3/4]. B's value is the q-row end, the member that never lets eps swamp a row; A's -1 matches neither population. The tensor-wide rms goes as -0.73, so -3/4 is equally defensible.
- **A's side remarks.** The k-bias zero gradient is confirmed. The γ₁ ↔ `proj` family is a real symmetry, but it is not what separates A from B here.

Scripts and raw output are in `/tmp/claude-0/-home-user/2068cd13-6c34-5792-bab4-d00dd31e3473/scratchpad/ref` (`g1.py`, `g2.py`, `lib.py`, `A_T30.txt`, `B_T30.txt`, `A_L3.txt`, `B_L3.txt`).

```json
{"cells": [
{"id": "patch_embed.weight:eps_init:depth", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "-1.017 +- 0.022 (Gram, init); -0.69 +- 0.03 after 1 step, -0.19 +- 0.03 after 20", "why": "Patch rows get gradient only through L independent 1/L-scaled attention branches, a random sum of size L^-1/2, so the Gram is L^-1 at init. B's 0 is the trained (coherent) value, which the slope drifts towards within a few steps."},
{"id": "patch_embed.bias:eps_init:depth", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "-0.504 +- 0.010 (rms g, init); -0.36 +- 0.03 after 1 step", "why": "Same backward signal as the patch-embedding weight, and Adam's eps is added to |g| ~ L^-1/2. B's 0 holds only once the blocks' Jacobians have aligned."},
{"id": "pos_embed:eps_init:depth", "verdict": "A", "correct": "open in [-1, 0]; -1 for the four patch-row directions, 0 for the class-token direction", "confidence": "medium", "measured": "top eigenvalue -0.032 +- 0.011; other eigenvalues -1.009 +- 0.020", "why": "A's declaration is what is measured: one class-row eigenvalue flat in depth and the patch-row eigenvalues going as 1/L. B's 0 tracks only the Frobenius norm and lets eps swamp four of the five directions as depth grows."},
{"id": "blocks.*.attn.qkv.weight:init_std:width", "verdict": "B", "correct": "-3/4", "confidence": "medium", "measured": "under B: q/k/v coords -0.25 +- 0.01, logit spread -0.49 +- 0.01, proj output +0.01 +- 0.02; under A's cells a qkv step's effect on the branch output via v decays as -0.46 +- 0.02", "why": "With the fixed 1/sqrt(d) scale and one std and lr for the fused matrix, a=3/4, b=1/4 is the only choice where both the logits and the v path move Theta(1) per step. A's -1/2 is stable but leaves the v rows n^-1/2 below maximal; B is right if q/k/v coordinates of n^-1/4 at init are allowed, which the v-proj gauge and O(1) logits support."},
{"id": "blocks.*.attn.qkv.weight:lr:width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "under B per unit lr: logits +0.27 +- 0.03, v-path branch +0.249 +- 0.012; under A per unit lr: logits +0.41 +- 0.05, v-path +0.04 +- 0.02", "why": "Under B's init both effects per unit lr grow as n^1/4, so lr n^-1/4 makes both flat (measured 0.02 and 0.00). Under A's init the two slices need different lr exponents and A's choice sacrifices the v rows."},
{"id": "blocks.*.attn.qkv.weight:eps_init:width", "verdict": "B", "correct": "1/2", "confidence": "medium", "measured": "+0.56 +- 0.05 (typical Gram eigenvalue, B's init); q/k-slice part alone -0.43 +- 0.06", "why": "With proj std n^-1/4 the v-slice backward signal has norm n^-1/4 and the input n^1/2, giving singular value n^1/4 and Gram n^1/2. A's 0 is self-consistent only under A's rejected init."},
{"id": "blocks.*.attn.qkv.weight:eps_trained:width", "verdict": "B", "correct": "1/2", "confidence": "medium", "measured": "+0.535 +- 0.08 (depth 1), +0.47 +- 0.15 (depth 3); q/k and v slices both about +0.5", "why": "Once aligned, the q/k slice reaches the v slice's n^1/4 singular value, so the fused spectrum is n^1/2 and the slices are comparable as the premise states. A's open range [0,1] comes from A's init, where the slices separate by n^1/2."},
{"id": "blocks.*.attn.qkv.weight:wd:width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "+0.266 +- 0.003 (trained, on qkv output coords), +0.253 +- 0.005 at depth 3", "why": "Under B a step moves q/k/v coordinates by the same order as their size, so decay balances the update at wd ~ 1/lr = n^1/4. A's 0 belongs to A's init and lr."},
{"id": "blocks.*.attn.qkv.bias:lr:width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "under B per unit lr: logits +0.255 +- 0.043, branch +0.250 +- 0.038; under A's cells the branch effect of a bias step decays as -0.485 +- 0.020", "why": "An Adam step moves q and v coordinates by lr, which must match their n^-1/4 scale for a Theta(1) effect on logits and branch output. A's -1/2 goes with A's init and under-trains the v bias."},
{"id": "blocks.*.attn.qkv.bias:eps_init:width", "verdict": "B", "correct": "open in [-5/4, -3/4]: -5/4 for the q rows, -3/4 for the v rows, k rows have zero gradient", "confidence": "low", "measured": "q rows -1.20 +- 0.02 (last three sizes -1.30 +- 0.03); v rows -0.73 +- 0.04; whole tensor rms -0.73 +- 0.04", "why": "At init the q rows' gradient is n^-5/4 and the v rows' n^-3/4, so B's value is the q-row end, the member that never lets eps dominate a row. A's -1 matches neither population under the correct init; -3/4 is equally defensible."},
{"id": "blocks.*.attn.qkv.bias:eps_trained:width", "verdict": "NEITHER", "correct": "-3/4", "confidence": "medium", "measured": "-0.715 +- 0.045 (depth 1; v rows -0.72, q rows -0.66); -0.54 +- 0.20 at depth 3", "why": "The backward signal at the v outputs has coordinates n^-3/4 and the aligned q rows match it, consistent with B's own weight eps of 1/2. B's -5/4 is excluded by 12 se and A's -1/2 belongs to A's init and is 5 se off at depth 1."},
{"id": "blocks.*.attn.qkv.bias:wd:width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "+0.215 +- 0.008 (last three sizes +0.251 +- 0.015), inconclusive on its own because it follows lr by construction", "why": "Both sides use wd ~ 1/lr for this zero-initialised bias, so the cell follows the lr verdict. The trained bias size scales as n^-1/4 under B's lr, confirming the reading."},
{"id": "blocks.*.attn.proj.weight:init_std:width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "proj output coords +0.011 +- 0.015 at init and -0.040 +- 0.007 trained with std n^-1/4 reading v coords of n^-1/4", "why": "A and B differ here by the exact v -> v/c, W_proj -> c W_proj symmetry with c = n^1/4, but the partner v slice is fixed by the fused qkv init of -3/4. With v coordinates n^-1/4 only std n^-1/4 keeps the branch output Theta(1)."},
{"id": "blocks.*.attn.proj.weight:lr:width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "per unit lr -0.273 +- 0.008; at B's lr -0.023 +- 0.008", "why": "The proj input has norm n^1/4, so a unit-singular-value step moves output coordinates by lr n^-1/4 and maximal update needs lr n^1/4. A's 0 is the gauge partner valid only with v coordinates Theta(1)."},
{"id": "blocks.*.attn.proj.weight:eps_init:width", "verdict": "B", "correct": "-1/2", "confidence": "medium", "measured": "-0.46 +- 0.05 (depth 1), -0.48 +- 0.06 (depth 3)", "why": "The gradient is backward signal (norm n^-1/2) times input (norm n^1/4), so singular value n^-1/4 and Gram n^-1/2. A's 0 assumes inputs of norm n^1/2."},
{"id": "blocks.*.attn.proj.weight:eps_trained:width", "verdict": "B", "correct": "-1/2", "confidence": "medium", "measured": "-0.525 +- 0.048 (depth 1), -0.56 +- 0.13 (depth 3)", "why": "Training does not change the scales of the proj input or its backward signal, so the exponent equals the init one. Measured slope agrees with -1/2 and excludes 0."},
{"id": "blocks.*.attn.proj.weight:wd:width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "-0.233 +- 0.002 (last three sizes -0.244 +- 0.005)", "why": "Update and weight both produce Theta(1) output coordinates, so wd ~ 1/lr = n^-1/4. A's 0 is the gauge partner under A's lr of 0."}
]}
```
