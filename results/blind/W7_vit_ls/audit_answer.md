I picked 26 cells covering every parameter class, both axes, and each of init, lr, eps and wd. **Four are falsified and three more are disputed**, and nearly all of them trace back to two roots:

1. **`attn.qkv.weight` lr along depth.** The claim says −1/2. My derivation and the measurements say 0.
2. **`head.weight` init std −3/2 along width.** It is stable, but it makes the first optimizer steps scale wrongly with width, which breaks the claimed `eps_init` width exponents.

There is also one stand-alone error: **`mlp.fc1.bias` wd along depth** should be 0, not +1/2.

## Method

- **Setup:** the exact source forward pass, with a Muon/AdamW implementation as specified. All claimed init and lr scalings were applied to the whole model. Two width cells are not claimed (qkv and proj init and lr), so I used −1/2 for their init and 0 for their lr.
- **Base settings:** Muon lr 0.05, Adam lr 0.01, eps ≈ 0 so it never interferes. Training on a fixed batch of 4 images.
- **Sizes and seeds:** width n ∈ {32…512} at L = 2, and depth L ∈ {1…16} at n = 64, with 3 seeds each. Slopes are pooled log–log least-squares fits ± standard error.
- **What I measured:**
  - Activation and logit scales at init and after 30 training steps.
  - The size of the quantity eps is added to: ‖M‖_F for Muon and rms √v̂ for Adam, at steps 1 and 3 (the "eps_init" reading) and step 30 (the "eps_trained" reading). The claim predicts a slope equal to the eps exponent.
  - The effect of one step on P alone, on the layer P feeds and on the logits.
  - The ratio of the decay's effect (lr·wd·P) to the update's effect, with the claimed wd. The claim predicts a slope of 0.

I ran two comparison sweeps: one with head init −1 instead of −3/2, and one with qkv lr depth 0 instead of −1/2.

## Key measurements (slope ± se)

| measurement | claim predicts | best alternative predicts | full claim | with the fix |
|---|---|---|---|---|
| depth: one qkv step's change of the qkv output (does the block's attention still learn?) | 0 (non-lazy) | — | **−0.49±0.01** (it simply follows lr, so the block goes lazy) | −0.00±0.01 (qkv lr = 0) |
| depth: attention logits after training | 0 | — | **−0.76±0.08** (attention freezes as L grows) | +0.06±0.04 |
| depth: qkv decay/update ratio | 0 | — | −0.41±0.01 | 0.00±0.01 |
| depth: fc1.bias decay/update ratio | 0 | — | **+0.52±0.07** | **+0.48±0.04** |
| width: logits at init | −1 (head −3/2) | −1/2 (head −1) | −1.02±0.07 | −0.52±0.07 |
| width, step-1 eps quantity: patch / cls / pos | −1/2 | — | **−0.94 / −0.96 / −0.96** | −0.44 / −0.46 / −0.46 (head −1) |
| width, step-1 eps quantity: hidden matrices | 0 | — | **−0.45** | +0.05 |
| width, step-1 eps quantity: vectors (LN, γ, biases) | −1 | — | **−1.41 to −1.48** | −0.91 to −0.99 |
| width, step-3 eps quantity: patch / fc1 / norm.w | −1/2 / 0 / −1 | — | −0.69 / −0.58 / −1.20 | −0.47 / +0.03 / −0.97 |
| width, step-30 eps quantity: fc1.w / norm.w / ls1 / head.w | 0 / −1 / −1 / +1/2 | — | −0.02 / −0.95 / −0.98 / +0.55 | +0.06 / −0.96 / −0.96 / +0.50 |
| width: update effect on own layer, patch / cls / head (logits) | 0 | ±1/2 | +0.04 / −0.00 / +0.01 | — |
| width: decay/update ratio, patch / cls / head | 0 | — | −0.02 / +0.03 / −0.01 | — |
| depth: one γ step's change of the stream (ls1 / ls2) | −1 | −1/2 | −0.91±0.04 / −1.01±0.07 | — |
| depth: γ decay/update ratio (ls1 / ls2) | 0 | — | −0.05 / −0.06 | — |
| depth, step-1 eps quantity: fc1.w / norm1.w / norm.w / ls2 | −1 / −1 / 0 / 0 | — | −1.02 / −1.00 / 0.00 / −0.04 | — |
| width: fc1 pre-activation / fc2 output at init | 0 | +1/2 / +1 (init exponent 0) | +0.00 / −0.01 | — |

## Reasoning per root

**qkv lr along depth.** LayerScale γ ∝ 1/L already turns the block's contribution into Θ(1/L). The Muon update U has singular values of about 1 whatever the gradient scale, so a block-internal lr ∝ L^−1/2 makes q, k and v change by only L^−1/2. That is the lazy regime that criterion 3 forbids. It is also inconsistent with the claim's own depth-0 lr for fc1, fc2 and proj, and with its depth-0 wd for qkv: decay balance needs wd ∝ 1/lr.

**Head init −3/2.** Stability allows any head init exponent ≤ −1, so −1 (the maximal member, standard muP) and −3/2 are both defensible. But at step 1 every backward signal goes through the initial head weights. With −3/2 those are n^{-1/2} smaller than the trained head (∝ 1/n), so every gradient scale at the first steps is off by n^{-1/2}. The step-30 ("trained") readings recover. With head init −1, every claimed eps exponent matches at every step.

**fc1.bias wd along depth.** Adam's update and the trained |b| (L^0.00±0.03) do not depend on depth, so wd should not either.

**Side note (not a claimed cell).** After training, attention logits grow with width as n^{+0.6–0.7} under qkv lr width 0 and the 1/√head_dim scale. The qkv width cells are not claimed, so I did not judge them.

Scripts and raw results are in `/tmp/claude-0/-home-user/fc98989a-5acf-5f5c-954f-97c36e19f172/scratchpad/vit/` (`harness.py`, `sweep.py`, `fit.py`, `res_*.json`).

```json
{"cells": [
{"id": "blocks.*.attn.qkv.weight|lr|depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "qkv-output change per step -0.49+-0.01 under claim (needs 0); with lr exponent 0: -0.00+-0.01", "confidence": "high", "why": "LayerScale gamma ~1/L already makes the block's contribution Theta(1/L), and Muon's update does not depend on gradient scale, so an L^-1/2 lr makes the attention features lazy (trained attention logits fall as L^-0.76+-0.08). With exponent 0 the qkv changes are depth-independent and the trained attention logits stay O(1) (+0.06+-0.04)."},
{"id": "blocks.*.attn.qkv.weight|wd|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "decay/update 0.00+-0.01 (with lr exponent 0); -0.41+-0.01 with the claimed lr", "confidence": "medium", "why": "With the supported lr (depth 0) the decay/update balance is depth-independent. The claim pairs it with lr -1/2, which would need wd +1/2, so the claim is internally inconsistent, but this cell is right."},
{"id": "blocks.*.attn.qkv.weight|eps_trained|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "||M|| step 30: -0.89+-0.02 (qkv lr 0); -0.22+-0.04 under the full claim; step 1: -1.02+-0.03", "confidence": "medium", "why": "The gradient reaching block internals is scaled by gamma ~1/L, and the slope stays near -1 at steps 1 and 30 once qkv lr is fixed. Under the claim's lazy qkv lr the trajectory distorts with depth."},
{"id": "blocks.*.mlp.fc1.bias|wd|depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "decay/update slope +0.48+-0.04 (qkv lr 0), +0.52+-0.07 (full claim); trained |b| slope +0.00+-0.03", "confidence": "high", "why": "Adam's update and the trained bias magnitude do not depend on depth, so the decay/update balance needs wd at L^0. The claimed L^1/2 makes decay dominate as depth grows."},
{"id": "head.weight|init_std|width", "claimed": "-3/2", "verdict": "CONVENTION", "supported": "-1 (or any <= -1)", "measured": "init logits -1.02+-0.07 (claim) vs -0.52+-0.07 (init -1); both stable", "confidence": "medium", "why": "Stability allows any exponent <= -1; -1 is the maximal muP member and -3/2 is another defensible pick. But -3/2 makes the step-1 backward signal n^-1/2 smaller than the trained one, which breaks the claimed eps_init width exponents (head init -1 makes them all hold)."},
{"id": "head.weight|lr|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "one-step logit change +0.01+-0.00", "confidence": "high", "why": "The 10 x n Muon update with spectral norm ~lr acts on an aligned input of norm sqrt(n). The logit change is width-flat, against +1/2 for lr exponent 0."},
{"id": "head.weight|wd|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "decay/update -0.01+-0.00", "confidence": "high", "why": "The trained head is lr times accumulated updates (entries ~1/n, measured -1.01), so wd ~ 1/lr. The balance is flat."},
{"id": "head.weight|eps_init|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "||M|| step 1: +0.50+-0.00, step 3: +0.53+-0.00", "confidence": "high", "why": "The head gradient is delta h^T with O(1) delta and O(1) LN-output coordinates, so its norm is ~sqrt(n). This does not depend on the head init."},
{"id": "patch_embed.weight|lr|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "one-step conv-output change +0.04+-0.02", "confidence": "high", "why": "The input dimension is a fixed 48 and the output is n-dimensional, so lr ~ sqrt(fan_out/fan_in) ~ sqrt(n). Exponent 0 would give -1/2."},
{"id": "patch_embed.weight|eps_init|width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1 (with the claimed head init; -1/2 with head init -1)", "measured": "||M|| step 1: -0.94+-0.02, step 3: -0.69+-0.02 (head init -1: -0.44, -0.47)", "confidence": "high", "why": "At the first steps the stream gradient goes through the initial head (~n^-3/2), not the trained one (~n^-1), so the gradient norm is n^-1/2 smaller than claimed. The claim's eps exponent only holds if the head init is -1."},
{"id": "patch_embed.weight|eps_trained|width", "claimed": "-1/2", "verdict": "INCONCLUSIVE", "supported": "-1/2 (with head init -1)", "measured": "||M|| step 30: -0.22+-0.11 (full claim), -0.57+-0.05 (head init -1)", "confidence": "low", "why": "With head init -1 the slope agrees with -1/2. Under the full claim the 30-step trajectory is still width-distorted, so the slope is noisy and away from -1/2."},
{"id": "patch_embed.weight|wd|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "decay/update -0.02+-0.01", "confidence": "high", "why": "Trained entries are O(1) while the update's output effect per unit lr is n^-1/2, so wd ~ n^-1/2 keeps the balance. Measured flat."},
{"id": "cls_token|lr|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "one-step stream change -0.00+-0.00", "confidence": "high", "why": "The n x 1 Muon update is a unit vector (coordinates n^-1/2), so lr ~ sqrt(n) gives Theta(1) coordinate changes. Measured exactly flat."},
{"id": "cls_token|eps_init|width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1 (with the claimed head init)", "measured": "||M|| step 1: -0.96+-0.03, step 3: -1.40+-0.08 (head init -1: -0.46, -0.47)", "confidence": "high", "why": "Same cause as patch_embed: at the first steps the stream gradient is set by the n^-3/2 head init. With head init -1 the claim's -1/2 holds."},
{"id": "blocks.*.mlp.fc1.weight|init_std|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "fc1 pre-activation at init +0.00+-0.00 (init exponent 0: +0.50)", "confidence": "high", "why": "With fan-in n and LN inputs of O(1) coordinates, std n^-1/2 keeps pre-activations Theta(1). The fc2 output is also flat (-0.01)."},
{"id": "blocks.*.mlp.fc1.weight|eps_init|width", "claimed": "0", "verdict": "FALSIFIED", "supported": "-1/2 (with the claimed head init)", "measured": "||M|| step 1: -0.45+-0.03, step 3: -0.58+-0.06 (head init -1: +0.05, +0.03)", "confidence": "high", "why": "The n^-3/2 head init shrinks every block gradient at the first steps by n^-1/2 relative to the trained regime. The claim's 0 holds only with head init -1."},
{"id": "blocks.*.mlp.fc1.weight|eps_trained|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "||M|| step 30: -0.02+-0.07 (claim), +0.06+-0.03 (head init -1)", "confidence": "medium", "why": "Once the head is trained (entries ~1/n), the gradient norm (preact grad ~1/n coordinates over 4n) x (input sqrt(n)) is O(1). Both runs agree."},
{"id": "blocks.*.mlp.fc1.weight|eps_init|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "||M|| step 1: -1.02+-0.03, step 3: -1.04+-0.05", "confidence": "high", "why": "The gradient into the block is multiplied by gamma ~1/L. Clean -1 at both early steps."},
{"id": "norm.weight|eps_init|width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-3/2 (with the claimed head init)", "measured": "sqrt(v) step 1: -1.46+-0.04, step 3: -1.20+-0.02 (head init -1: -0.96, -0.97)", "confidence": "high", "why": "The gradient on the final LN is W_head^T delta, which at the first steps scales like the head init (n^-3/2), not the trained head (n^-1). With head init -1 the claim's -1 holds."},
{"id": "norm.weight|eps_trained|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(v) step 30: -0.95+-0.01", "confidence": "high", "why": "Once the trained head entries are ~1/n, the final-LN gradient is ~1/n per coordinate. Agrees in both runs."},
{"id": "norm.weight|eps_init|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "sqrt(v) step 1: 0.00+-0.03", "confidence": "high", "why": "The final LN gradient does not pass through any LayerScale. Flat in depth, against -1 for the in-block alternative."},
{"id": "blocks.*.norm1.weight|eps_init|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(v) step 1: -1.00+-0.03", "confidence": "high", "why": "The gradient into norm1 is scaled by gamma_1 ~1/L. Measured exactly -1."},
{"id": "blocks.*.ls1.gamma|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step stream increment -0.91+-0.04 (-1.05 under full claim)", "confidence": "high", "why": "Adam's gamma step is ~lr per coordinate, times an O(1) branch, so lr ~1/L gives the required Theta(1/L) per block. An L^-1/2 lr would give a -0.5 slope."},
{"id": "blocks.*.ls1.gamma|eps_init|width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "-3/2 (with the claimed head init)", "measured": "sqrt(v) step 1: -1.41+-0.03 (head init -1: -0.91+-0.03); step 30: -0.98+-0.04 (so eps_trained -1 holds)", "confidence": "high", "why": "The gamma gradient is (stream gradient) x (branch output), with the stream gradient set by the n^-3/2 head init at step 1. eps_trained -1 is confirmed at step 30."},
{"id": "blocks.*.ls2.gamma|wd|depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update -0.06+-0.03 (qkv lr 0); trained |gamma| slope -1.06+-0.03", "confidence": "high", "why": "Trained gamma ~1/L while Adam's update is O(1) per coordinate, so wd ~L keeps lr*wd*gamma comparable to lr*U. Exponent 0 would give a -1 slope."},
{"id": "blocks.*.ls2.gamma|eps_trained|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "sqrt(v) step 30: +0.10+-0.03 (qkv lr 0); step 1: -0.04+-0.03", "confidence": "medium", "why": "The gamma gradient is not multiplied by gamma itself, so it is depth-flat. The small positive trained slope is far from the in-block alternative of -1."},
{"id": "head.bias|eps_init|width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "sqrt(v) step 1: -0.00+-0.00", "confidence": "high", "why": "Its gradient is the softmax error, which is O(1) and width-free."}
]}
```
