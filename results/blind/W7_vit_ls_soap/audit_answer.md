I measured 25 cells. Three are falsified, 20 hold, one is a convention and one is inconclusive.

All experiments use the source `model.py` in float64 with the claimed init/lr/eps/wd applied to every parameter, and SOAP/Adam as specified. Every size sweep uses ≥3 seeds (5–6 for the init and one-step runs). Slopes are mean ± standard error of per-seed log-log fits, with the last-interval ("tail") slope as a check on asymptotics. Width runs use n ∈ {32…512} at L=2 (trained runs n ≤ 256). Depth runs use L ∈ {1…16 or 32} at n=64. Scripts are in `/tmp/claude-0/-home-user/b1518595-7eec-5d1a-b1cf-04ac7e51eab8/scratchpad/` (`expA.py` init and gradient scales, `expB.py` one step on one parameter, `expC.py` trained regime: 30 steps, then eps and decay/update ratios).

**A note on the measurements.** Literal SOAP with a negligible eps (1e-12) blew up with width from step 2. The update's spectral norm grew about ∝ n (fc1: 36 → 144 → 537 for n = 32 → 128 → 512), because new gradient directions land in the stale eigenbasis's null space and get normalised entry by entry. That breaks the task's "diagonal to within eps" premise, so I didn't count it against the claim. I re-ran with each eps set to 0.3× its base-size gradient scale and then scaled by the claimed eps exponents. The blow-up went away (attention-score max slope +0.03, logit max +0.09, stream +0.12 along width). In practice, the claimed eps exponents are what keep the premise true.

## Falsified cells

**1. `blocks.*.ls1.gamma:init_std:depth`: claimed −3/2.**
- **My derivation:** −1. The attention branch output is Θ(1) and depth-independent at init (measured attn0 slope −0.004 along depth), so criterion 3 (each block changes the stream by Θ(1/L)) needs γ₁ ∝ 1/L, the same as γ₂. Nothing in the attention branch depends on depth.
- **What the claim predicts:** the attention branch's per-block stream change scales L^−3/2, against L^−1 for the alternative.

| quantity (along depth) | under the claim | with ls1 init exponent −1 |
|---|---|---|
| per-block stream change at init, ls1·attn | −1.504 ± 0.013 | −1.004 ± 0.013 |
| per-block stream change at init, ls2·mlp (control) | −1.002 ± 0.006 | — |
| stream change from one step on `attn.proj` alone | −1.511 ± 0.009 | −1.011 ± 0.009 |

The claim also contradicts itself: at init, every attention-branch gradient (qkv, proj, norm1) scales −1.51 under the claim, while the table gives −1 for their `eps_init` depth.

**2. `norm.bias:lr:depth`: claimed −1/2.**
- **My derivation:** 0. The final LayerNorm bias reaches the logits only through `head`, so nothing about it depends on depth.
- **Measurement:** logit change from one Adam step on `norm.bias` alone, along depth.

| setting | slope |
|---|---|
| under the claim | −0.495 ± 0.014 |
| lr exponent 0 | +0.005 ± 0.014 |
| control: `norm.weight` with lr exponent 0 | −0.003 ± 0.006 |

With the claimed lr the parameter freezes as L grows, which violates criterion 2. A knock-on effect: under the claimed lr, `norm.bias`'s decay-to-update ratio drifts with depth (slope +0.63). With lr exponent 0, wd exponent 0 is consistent.

**3. `blocks.*.norm1.weight:eps_init:width`: claimed −3/2.**
- **My derivation:** −1. The stream gradient scales n⁻¹ (head init ∝ n⁻¹). The path back through proj (std n^−1/4) and the v rows of qkv (std n^−3/4) has backward gain Θ(1), because its forward gain is Θ(1). So the gradient at the norm1 output scales n⁻¹, the same as for `norm1.bias`, which the table itself gives as −1.

| norm1 gradient along width | slope |
|---|---|
| weight, at init | −0.976 ± 0.033 |
| bias, at init | −1.010 ± 0.039 |
| weight, trained | −1.094 ± 0.092 |

## Cells that hold, and the remaining verdicts

**One-step size-independence along width** (output change of the layer P feeds; the claim predicts slope 0):

| cell | claimed | measured | alternative tested |
|---|---|---|---|
| `qkv.weight:lr:width` | −1/4 | Δscores −0.042 ± 0.005; Δq/q +0.009 ± 0.012 | lr exponent 0: Δscores +0.208 ± 0.005 (grows) |
| `qkv.weight:init_std:width` | −3/4 | init scores −0.503 (→0, stable); q, v −0.25; branch output −0.003 | init exponent −1/2: Δscores +0.208 ± 0.005, so logits blow up once queries align with keys |
| `attn.proj.weight:lr:width` | 1/4 | −0.005 ± 0.010 | derivation: exponent 0 gives −1/4 |
| `patch_embed.weight:lr:width` | 1/2 | 0.000 (exact) | 0 gives −1/2 (the update is linear in lr) |
| `cls_token:lr:width` | 1/2 | 0.000 | 0 gives −1/2 |
| `head.weight:lr:width` | −1/2 | 0.000 | 0 gives +1/2 |

The qkv init trade-off: with one fused tensor, v and q/k coordinates shrink as n^−1/4 at init (a mild hidden-coordinate collapse). The proj init of −1/4 restores the branch output. The alternative, init −1/2, keeps v at Θ(1) but breaks logit stability. So the claim's choice is the one that satisfies criterion 1.

**Depth checks:**
- `ls1.gamma:lr:depth` −1: −1.000 ± 0.014.
- `ls2.gamma:lr:depth` −1: −1.000 ± 0.006.
- `ls2.gamma:init_std:depth` −1: −1.002 ± 0.006.
- `mlp.fc1.weight:lr:depth` 0: stream change from one fc1 step is −0.83 ± 0.01 (tail −0.96), which is Θ(1/L) per block; fc1's own output change is Θ(1) for L ≥ 2.
- `qkv.weight:eps_init:depth` −1: measures −1.514 ± 0.006 under the claimed table, but −1.014 ± 0.006 once ls1 init is corrected. I count it as HOLDS because its error comes entirely from cell 1.

**Eps (gradient scale against the claimed exponent):**

| cell | claimed | at init | trained |
|---|---|---|---|
| `head.weight` eps, width | 1/2 | +0.496 ± 0.002 | +0.461 ± 0.016 |
| `patch_embed.weight:eps_init:width` | −1/2 | −0.557 ± 0.023 | — |
| `norm.weight:eps_trained:width` | −1 | −0.956 ± 0.015 | −0.948 ± 0.021 |
| `fc1.weight:eps_trained:depth` | −1 | −1.027 ± 0.012 | −0.74 ± 0.08 (tail −1.01) |

The trained depth slope for fc1 is biased upward because the loss rises with L (+0.15).

**Weight decay.** R is the ratio of one step's update effect to the decay's effect on the layer output, in the trained regime. wd should scale like R.
- `head.weight:wd:width` 1/2: R slope +0.492 ± 0.069.
- `patch_embed.weight:wd:width` −1/2: −0.58 ± 0.13.
- `qkv.weight:wd:width` 1/4: +0.32 ± 0.10.
- `ls2.gamma:wd:depth` 1: +1.22 ± 0.06 (ls1: +1.06 ± 0.03).

**Convention.** `head.weight:init_std:width` −1 (μP) and −1/2 (standard parameterisation) both keep logits O(1); the measured init logit slope is −0.47. The −1/2 choice would raise the stream gradient to n^−1/2 and shift every upstream eps exponent by +1/2. The claim's eps column is consistent only with −1.

**Inconclusive.** `patch_embed.bias:eps_trained:depth` 0. Patch tokens get gradient only through attention, with each block's contribution roughly independent at init. That gives −0.53 ± 0.02 with ls1 corrected (−1.03 under the claim). Trained, it measures +0.28 ± 0.08, contaminated by the loss rising with L. The claimed 0 needs fully coherent block contributions, which I couldn't separate from the alternatives.

```json
{"cells": [
{"id": "blocks.*.ls1.gamma:init_std:depth", "claimed": "-3/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "-1.504 +- 0.013 (block stream change); -1.004 +- 0.013 with exponent -1", "confidence": "high", "why": "The attention branch output is Theta(1) and depth-independent at init, so criterion 3 needs gamma1 ~ 1/L exactly as for gamma2; the claimed -3/2 makes the attention block change the stream by L^-3/2 and its inner updates act at L^-3/2 (proj step: -1.511 +- 0.009). It also contradicts the claimed eps_init depth of -1 for the attention-branch parameters, whose gradients measure -1.51 under this init."},
{"id": "norm.bias:lr:depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "-0.495 +- 0.014 (logit change per step); +0.005 +- 0.014 with exponent 0", "confidence": "high", "why": "The final LayerNorm bias reaches the logits only through the head, so its effect per step has no depth dependence; the claimed lr makes it freeze as L grows. Its decay-to-update ratio then also drifts (+0.63) under the claim, whereas exponent 0 is consistent with the claimed wd 0."},
{"id": "blocks.*.norm1.weight:eps_init:width", "claimed": "-3/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "-0.976 +- 0.033 (init); -1.094 +- 0.092 (trained)", "confidence": "high", "why": "The backward path proj (n^-1/4) then qkv's v rows (n^-3/4) has Theta(1) gain, so the norm1-output gradient scales like the stream gradient, n^-1. It matches norm1.bias (-1.010), which the claim itself gives as -1."},
{"id": "blocks.*.attn.qkv.weight:init_std:width", "claimed": "-3/4", "verdict": "HOLDS", "supported": "-3/4", "measured": "scores at init -0.503 +- 0.004; one-step dscores -0.042 +- 0.005 vs +0.208 +- 0.005 for init -1/2", "confidence": "high", "why": "With the fixed 1/sqrt(head_dim) scale and fused qkv, q and k must sit at n^-1/4 so that aligned q.k stays O(1); init -1/2 makes the logit change grow as n^1/4. The cost is that v also scales n^-1/4 at init, which the proj init -1/4 compensates (branch output slope -0.003)."},
{"id": "blocks.*.attn.qkv.weight:lr:width", "claimed": "-1/4", "verdict": "HOLDS", "supported": "-1/4", "measured": "dscores -0.042 +- 0.005, dq/q +0.009 +- 0.012; lr exponent 0 gives +0.208 +- 0.005", "confidence": "high", "why": "SOAP's unit-spectrum update moves q,k by n^-1/4, the largest change that keeps aligned logits O(1). The alternative exponent 0 grows the attention-logit change as n^1/4."},
{"id": "blocks.*.attn.qkv.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.014 +- 0.006 with ls1 init -1; -1.514 +- 0.006 under the claimed ls1 init", "confidence": "medium", "why": "The qkv gradient carries one factor of gamma1, so it scales 1/L once ls1 is initialised at 1/L. Under the table as a whole it measures -3/2, an error inherited entirely from the ls1 init cell."},
{"id": "blocks.*.attn.proj.weight:lr:width", "claimed": "1/4", "verdict": "HOLDS", "supported": "1/4", "measured": "-0.005 +- 0.010 (output change per step)", "confidence": "high", "why": "The input y has coordinates n^-1/4 (norm n^1/4), so a unit-spectral update needs lr ~ n^1/4 to change the output by Theta(1). The measured change is flat; exponent 0 would give -1/4."},
{"id": "patch_embed.weight:lr:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "0.000 +- 0.000 (patch output change)", "confidence": "high", "why": "Fan-in is fixed at 48 and the fan-out n grows, so a unit-spectral update needs lr ~ sqrt(n) for Theta(1) coordinate change. The measured slope is exactly 0; exponent 0 would give -1/2."},
{"id": "cls_token:lr:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "0.000 +- 0.000", "confidence": "high", "why": "As an n x 1 matrix, SOAP's update is a unit vector, so its coordinates are 1/sqrt(n) and lr must grow as sqrt(n). The measured change is exactly flat."},
{"id": "head.weight:lr:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "0.000 +- 0.000 (logit change)", "confidence": "high", "why": "A unit-spectral update acting on an aligned input of norm sqrt(n) changes the logits by sqrt(n), so lr must scale n^-1/2. The measured logit change is exactly flat."},
{"id": "head.weight:eps_trained:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "+0.461 +- 0.016 (trained); +0.496 +- 0.002 (init)", "confidence": "high", "why": "The gradient is a sum of 4 outer products of Theta(1) logit errors with inputs of norm sqrt(n), so its singular values grow as sqrt(n). This is seen both at init and after training."},
{"id": "head.weight:wd:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "+0.492 +- 0.069 (update/decay effect ratio)", "confidence": "high", "why": "The decay changes the logits by lr*wd*O(1) and the update by Theta(1), so wd ~ 1/lr ~ sqrt(n). The measured ratio grows with the predicted slope."},
{"id": "patch_embed.weight:wd:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.58 +- 0.13", "confidence": "medium", "why": "The embedding is Theta(1), so balancing decay against update gives wd ~ 1/lr ~ n^-1/2. The measured ratio matches within error, with a pre-asymptotic spread."},
{"id": "blocks.*.attn.qkv.weight:wd:width", "claimed": "1/4", "verdict": "HOLDS", "supported": "1/4", "measured": "+0.32 +- 0.10", "confidence": "medium", "why": "The q/k/v outputs and their per-step updates are both n^-1/4, so wd ~ 1/lr ~ n^1/4. The measurement is about 3 SE from 0 and 2 SE from 1/2."},
{"id": "blocks.*.ls2.gamma:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+1.22 +- 0.06 (ls1: +1.06 +- 0.03)", "confidence": "medium", "why": "gamma ~ 1/L while the Adam update ~ 1/L in absolute terms but lr*wd*gamma ~ wd/L^2, so wd ~ L. Both LayerScale vectors measure close to 1."},
{"id": "blocks.*.ls1.gamma:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.000 +- 0.014 (stream change per step)", "confidence": "high", "why": "The Adam update of gamma is Theta(lr) per entry against a Theta(1) branch, so lr ~ 1/L gives a Theta(1/L) per-block change. This is measured exactly."},
{"id": "blocks.*.ls2.gamma:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.002 +- 0.006 (block stream change at init)", "confidence": "high", "why": "The MLP branch is Theta(1), so gamma2 ~ 1/L gives Theta(1/L) per block. It is the control for the ls1 cell."},
{"id": "blocks.*.mlp.fc1.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "stream change -0.83 +- 0.01 (tail -0.96); fc1 output change Theta(1) for L>=2", "confidence": "medium", "why": "SOAP is invariant to the 1/L gradient scale, so the inner features move Theta(1) and gamma2 brings the stream change to 1/L. The slope approaches -1 at large L."},
{"id": "blocks.*.mlp.fc1.weight:eps_trained:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "init -1.027 +- 0.012; trained -0.74 +- 0.08 (tail -1.01)", "confidence": "medium", "why": "The gradient carries one factor of gamma2 ~ 1/L. The trained slope is biased up by the loss rising with L, and its tail is -1."},
{"id": "patch_embed.weight:eps_init:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.557 +- 0.023 (tail -0.511)", "confidence": "high", "why": "The stream-gradient coordinates scale n^-1 (norm n^-1/2) against fixed 48-dim inputs, so the singular values scale n^-1/2. The tail slope is -0.51."},
{"id": "norm.weight:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.948 +- 0.021 (trained); -0.956 +- 0.015 (init)", "confidence": "high", "why": "The gradient is head^T g, with head entries ~ 1/n, giving coordinates ~ 1/n. This holds both at init and after training."},
{"id": "head.weight:init_std:width", "claimed": "-1", "verdict": "CONVENTION", "supported": "-1 (muP) or -1/2 (standard)", "measured": "init logits -0.474 +- 0.048", "confidence": "medium", "why": "Both -1 and -1/2 keep the logits O(1) and leave the max-update lr unchanged. The -1/2 choice raises every upstream gradient by n^1/2 and would shift all the eps exponents, and the claim's eps column is consistent only with -1."},
{"id": "patch_embed.bias:eps_trained:depth", "claimed": "0", "verdict": "INCONCLUSIVE", "supported": "0 (coherent trained blocks) or -1/2 (independent blocks, as at init)", "measured": "init -0.534 +- 0.021 (with ls1 fixed); trained +0.28 +- 0.08 (loss rising with L)", "confidence": "low", "why": "Patch tokens get gradient only through each block's attention, and at init those L contributions add incoherently, giving L^-1/2. The claimed 0 assumes full trained alignment, and the trained measurement is contaminated by depth-dependent loss."}
]}
```
