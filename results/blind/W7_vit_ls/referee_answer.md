# Referee report: ViT + LayerScale, Muon/AdamW — 16 disputed cells

**Outcome:** B is right on 13 of the 14 attention cells, neither side is right on `qkv.bias|eps_trained|width` (correct value −3/4), and A is right on both patch-embedding `eps_init` depth cells.

## Setup of the measurements

- **Model and optimizer:** the source's model in float64, with Muon and AdamW implemented exactly as specified, one group per tensor.
- **Coefficients:** base init 0.02 / 0.1 at width 32, depth 1, with all undisputed exponents taken from the context rows.
- **Base constants (my choice):** Muon lr 0.02, AdamW lr 0.002, wd 0, eps negligible. The eps and wd cells are therefore read off the quantity eps is added to and off decay-versus-update effects, not off dynamics.
- **Group 1:** widths 32, 64, 128, 256, 512 at depth 2, 4 seeds, 32 fixed random images with random labels. Each side's full attention scheme was trained separately and measured at init and after 30 steps (repeated at 80 steps).
- **Group 2:** depths 1, 2, 4, 8, 16, 32 at width 64, 8 seeds, steps 1–8.
- **Fits:** slopes are log-log least squares ± standard error over all (size, seed) points.

## Linked group 1: attention projections, width

### Derivation

Write x for the LayerNorm output (coordinates Θ(1), norm √n). The Muon update U has O(1) singular values, so U·x has Θ(1) coordinates per unit lr for `qkv`. The backward signal into a branch output is about n⁻¹ per coordinate, set by the head.

The attention scale is fixed at 1/√d with d = n/2 and no knob. Once queries align with keys, the logit is about √d·|q_coord|·|k_coord|. Stable logits with q and k both learning features therefore need q and k coordinates of order n^(−1/4).

Because the q, k and v rows share one tensor, one init and one lr, the value rows inherit that n^(−1/4) scale, and `proj` has to absorb it. That gives B's scheme:

| cell | B's value | why |
|---|---|---|
| `qkv` init | −3/4 | q, k, v coordinates = std·√n = n^(−1/4) |
| `qkv` lr | −1/4 | Δq ~ n^(−1/4), so Δlogit = d·n^(−1/4)·n^(−1/4)/√d = Θ(1) and Δq/q = Θ(1) |
| `proj` init | −1/4 | output = n^(−1/4)·√n·n^(−1/4) = Θ(1) |
| `proj` lr | +1/4 | U·y ~ n^(−1/4) per unit lr |
| `qkv` eps (init and trained) | +1/4 | value-part ‖G‖ = n^(−3/4)·√n·√n; the query part is n^(−1/4) at init and rises to n^(+1/4) when aligned, so the parts balance |
| `proj` eps | −1/4 | ‖G‖ = ‖δ‖·‖y‖ = n^(−1/2)·n^(1/4) |
| `qkv` wd | +1/4 | same answer on q/k/v coordinates and on logits |
| `proj` wd | −1/4 | decay effect lr·wd·Θ(1) against update effect lr·n^(−1/4) |
| `qkv.bias` lr, wd | −1/4, +1/4 | bias step must match Δq; trained bias ~ lr |

A's scheme (init −1/2, lr −1/2, `proj` −1/2 / 0) is stable, but it cannot meet criterion 2:

- **Value rows:** they need lr⁰ while the query/key rows need lr^(−1/2). With the fused lr at n^(−1/2), a value-row step moves the branch by only n^(−1/2).
- **Query/key rows:** Δq/q ~ n^(−1/2), so the q–k interaction is linearised (lazy).
- **A's own declarations:** the open wd range [0, 1/2] and the split `eps_trained` families are symptoms of this mismatch. They disappear under B's scheme.

This is not an EQUIVALENT case. The value/proj rescaling symmetry would require A's `qkv` lr to be multiplied by n^(−1/4), giving −3/4, but B has −1/4. The two schemes also differ in function space, as the measurements show.

One caveat: under B the q, k, v coordinates shrink as n^(−1/4) at init, which a strict reading of "hidden coordinates Θ(1) at init" would count against it. The residual stream and the branch output stay Θ(1), and A's alternative gives up maximal update and feature learning, which criteria 2 and 3 put first. I judge B, and this caveat is why confidence on the init cells is not higher.

### Predictions stated before running

- **Branch output after training:** B's scheme slope 0; A's scheme negative, heading to −1/2.
- **lr demanded per part, in B's state:** query/key rows → logits +1/4, value rows → branch +1/4, `proj` → branch −1/4.
- **lr demanded per part, in A's state:** +1/2 for logits and 0 for value rows, i.e. a conflict.
- **`qkv.bias` gradient in B's state:** query slice −5/4 at init and −3/4 trained; value slice −3/4 at both.

### Measured slopes versus width (30 steps unless noted)

| quantity | A-scheme state | B-scheme state | reading |
|---|---|---|---|
| init q coordinate rms | −0.002 ± 0.007 | −0.252 ± 0.007 | by construction |
| init branch output | +0.001 ± 0.017 | +0.001 ± 0.017 | both stable at init; does not separate the claims |
| trained branch output | −0.313 ± 0.031 (80 steps: −0.340 ± 0.022) | −0.002 ± 0.028 (80 steps: −0.001 ± 0.018) | A's branch shrinks; B's stays Θ(1) |
| trained logits rms | −0.085 ± 0.015 | +0.053 ± 0.021 | both O(1) |
| Δlogit per lr, query/key rows (trained) | +0.221 ± 0.018 (init +0.42) | +0.287 ± 0.030 | B: lr −1/4 |
| Δbranch per lr, value rows (trained) | −0.044 ± 0.031 | +0.258 ± 0.025 | B: lr −1/4, same as query/key; A: conflict |
| Δbranch per lr, `proj` (trained) | −0.338 ± 0.038 | −0.253 ± 0.034 | B: lr +1/4 |
| Δlogit per lr, bias query slice (trained) | +0.251 ± 0.013 | +0.289 ± 0.015 | B: lr −1/4 |
| ‖G `qkv`‖ at init | −0.077 ± 0.026 | +0.173 ± 0.026 | between the claims, nearer B's 1/4 |
| ‖G `qkv`‖ trained, whole | −0.004 ± 0.035 | +0.320 ± 0.035 | B's 1/4 within 2 se |
| ‖G `qkv`‖ trained, q / k / v parts | q +0.018 ± 0.065 | +0.35 / +0.32 / +0.32 | parts balanced only under B; A's q-dominated +1/2 not seen even in A's own state |
| ‖M `qkv`‖ at 80 steps | +0.716 ± 0.060 | +0.222 ± 0.064 | B's 1/4 |
| ‖G `proj`‖ at init | −0.039 ± 0.028 | −0.289 ± 0.028 | B's −1/4 |
| ‖G `proj`‖ trained (80 steps: ‖M‖) | −0.304 ± 0.038 | −0.179 ± 0.035 (−0.283 ± 0.052) | B's −1/4 |
| bias gradient at init, query / value slice | −1.05 / −1.05 | −1.300 ± 0.049 / −0.804 ± 0.045 | query −5/4, value −3/4 |
| bias gradient trained, query / value slice | −0.98 / −1.14 | −0.649 ± 0.065 / −0.720 ± 0.038 | about −3/4, not −5/4 |
| trained bias rms | −0.490 ± 0.016 | −0.214 ± 0.017 | wd = −lr exponent: +1/4 under B |
| decay effect on q coordinate (trained) | −0.110 ± 0.007 | −0.220 ± 0.008 | with Δq per lr at +0.03, wd = +0.25 |
| decay effect on logits (trained) | −0.082 ± 0.015 | +0.052 ± 0.021 | with update at +0.287, wd = +0.24 |
| decay effect on branch via `proj` (trained) | −0.322 ± 0.032 | −0.002 ± 0.029 | with update at −0.253, wd = −0.25 |

Other observations:

- **Loss across widths:** after 30 steps the loss stays flat under B (1.94 → 1.92) and degrades under A (1.94 → 2.11).
- **Key bias slice:** its gradient is about 1e-20, confirming A's zero-gradient statement.
- **80-step run:** the loss is near zero there, so raw gradient norms are noisy. For example, the bias query slice in B's state reads −0.94 ± 0.26. I rely on the 30-step values for the eps cells.
- **Pre-asymptotic slopes:** several are short of their limits, e.g. A-state Δlogit per lr at +0.22 against a predicted +1/2, and B-state init ‖G `qkv`‖ at +0.17 against 1/4.

### Verdicts

- **All `qkv.weight` and `proj.weight` cells, plus `qkv.bias` lr and wd:** B.
- **`qkv.bias|eps_init`:** B. One eps serves a value slice at −3/4 and a query slice at −5/4, so the cell is really a family [−5/4, −3/4]. B's −5/4 is the query-slice member and never dominates any slice. A's −1 matches neither slice of the correct scheme.
- **`qkv.bias|eps_trained`:** NEITHER. Both slices sit at −3/4 after alignment (measured −0.65 ± 0.07 and −0.72 ± 0.04). B's −5/4 is the init query-slice value carried over, and A's −1/2 belongs to A's scheme.

## Linked group 2: patch embedding, `eps_init` versus depth

### Derivation

The loss reads only the class token. Patch tokens therefore have no direct gradient path; they reach the loss only through attention inside the blocks. Each block contributes a term of size γ ~ 1/L through its own `proj`·W_v.

- **At init:** those matrices are independent across blocks, so the L terms add incoherently: (1/L)·√L = L^(−1/2). Paths through two blocks are smaller, about L⁻¹.
- **After training:** the terms align and add coherently, giving L⁰, which matches the agreed `eps_trained` value of 0.
- **Why `cls_token` and `pos_embed` differ:** the class-token row has a direct path, so their agreed 0 is consistent with this.

Predictions before running: A expects slope −1/2 at step 1, B expects 0. The `pos_embed` class row should be 0 and its patch rows −1/2.

### Measured slopes versus depth

| step | ‖G `patch_embed.weight`‖ | ‖M `patch_embed.weight`‖ | rms grad `patch_embed.bias` | ‖G `cls_token`‖ |
|---|---|---|---|---|
| 1 | −0.482 ± 0.015 | −0.482 ± 0.015 | −0.497 ± 0.030 | +0.012 ± 0.024 |
| 2 | −0.376 ± 0.016 | −0.390 ± 0.015 | −0.386 ± 0.026 | +0.020 ± 0.020 |
| 3 | −0.307 ± 0.024 | −0.330 ± 0.019 | −0.280 ± 0.035 | +0.002 ± 0.027 |
| 4 | −0.215 ± 0.020 | −0.242 ± 0.017 | −0.203 ± 0.032 | +0.018 ± 0.033 |
| 8 | −0.159 ± 0.024 | −0.184 ± 0.019 | −0.159 ± 0.037 | −0.040 ± 0.024 |

The `pos_embed` patch rows give −0.497 ± 0.029 at step 1, and its class row gives +0.012 ± 0.024.

### Verdict

A for both cells. The first step from initialisation shows −1/2 cleanly. The exponent then drifts towards the trained value 0 within a handful of steps, at a rate that depends on the base lr I chose. B's 0 is the trained value, which is already the agreed `eps_trained` cell, and at step 1 it makes eps/‖M‖ grow like √L. Confidence is medium because "first steps" covers a transient: by step 4 the slope is already about −0.2.

```json
{"cells": [
{"id": "blocks.*.attn.qkv.weight|init_std|width", "verdict": "B", "correct": "-3/4", "confidence": "medium", "measured": "trained attn-branch output vs width: A-scheme -0.313 +- 0.031, B-scheme -0.002 +- 0.028 (init q coord: A -0.002, B -0.252 by construction)", "why": "With the fixed 1/sqrt(head_dim) scale, aligned q.k logits stay O(1) with feature-learning q/k only if q,k coordinates are n^-1/4, i.e. std n^-3/4. A's n^-1/2 is stable but leaves q/k lazy and the value rows under-trained, and its branch output shrinks with width in the measurement."},
{"id": "blocks.*.attn.qkv.weight|lr|width", "verdict": "B", "correct": "-1/4", "confidence": "high", "measured": "B-state per-unit-lr: dlogit(q/k rows) +0.287 +- 0.030, dbranch(v rows) +0.258 +- 0.025; A-state: +0.221 +- 0.018 and -0.044 +- 0.031", "why": "Under B's init both the query/key rows and the value rows demand lr n^-1/4, so one fused lr is maximal for all parts. Under A's init the parts demand -1/2 and 0, so A's -1/2 makes the value update vanish as n^-1/2."},
{"id": "blocks.*.attn.qkv.weight|eps_init|width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "|G_qkv|_F at init: B-state +0.173 +- 0.026 (pre-asymptotic), A-state -0.077 +- 0.026", "why": "The init gradient is value-dominated: delta_v ~ n^-3/4 per coordinate times |x| = sqrt(n) gives Frobenius n^1/4. The measured slope is positive and short of 1/4 at these widths, while A's 0 belongs to A's init."},
{"id": "blocks.*.attn.qkv.weight|eps_trained|width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "B-state trained |G| +0.320 +- 0.035 (q/k/v parts +0.35/+0.32/+0.32), |M| at 80 steps +0.222 +- 0.064; A-state |G| -0.004 +- 0.035", "why": "Under the correct scheme the query and value parts of the fused gradient balance at n^1/4 once aligned, so there is no family. A's q-dominated +1/2 is not observed even in A's own trained state."},
{"id": "blocks.*.attn.qkv.weight|wd|width", "verdict": "B", "correct": "1/4", "confidence": "high", "measured": "B-state trained: decay effect on q -0.220 +- 0.008 vs update +0.027 +- 0.028 (wd +0.25); on logits +0.052 +- 0.021 vs +0.287 +- 0.030 (wd +0.24)", "why": "With q,k ~ n^-1/4 and lr n^-1/4, decay matches the update at wd n^1/4 whether measured on coordinates or on logits. A's open range [0,1/2] is an artefact of its lazy q/k scheme."},
{"id": "blocks.*.attn.qkv.bias|lr|width", "verdict": "B", "correct": "-1/4", "confidence": "high", "measured": "B-state trained per-unit-lr: dlogit(bias q slice) +0.289 +- 0.015, dbranch(bias v slice) +0.267 +- 0.025", "why": "An Adam step of size lr on the bias must match the n^-1/4 scale of the q,k,v coordinates, and both slices then give Theta(1) effects at lr n^-1/4. A's -1/2 follows from A's qkv scheme, which fails maximal update."},
{"id": "blocks.*.attn.qkv.bias|eps_init|width", "verdict": "B", "correct": "-5/4 (query slice; value slice -3/4, key slice zero gradient)", "confidence": "medium", "measured": "B-state init bias-grad rms: q slice -1.300 +- 0.049, v slice -0.804 +- 0.045; key slice ~1e-21", "why": "At init the query-slice gradient is n^-5/4 and the value-slice gradient n^-3/4, so one eps serves two scales and B's -5/4 is the never-dominating query-slice member. A's -1 matches neither slice of the correct scheme."},
{"id": "blocks.*.attn.qkv.bias|eps_trained|width", "verdict": "NEITHER", "correct": "-3/4", "confidence": "medium", "measured": "B-state trained (30 steps) bias-grad rms: q slice -0.649 +- 0.065, v slice -0.720 +- 0.038 (80 steps, noisy: -0.94 +- 0.26, -0.79 +- 0.20)", "why": "After alignment dL/dlogit becomes Theta(1), so the query-slice gradient rises from n^-5/4 to n^-3/4 and meets the value slice. B's -5/4 is the init value carried over and A's -1/2 belongs to A's scheme."},
{"id": "blocks.*.attn.qkv.bias|wd|width", "verdict": "B", "correct": "1/4", "confidence": "medium", "measured": "trained bias rms: B-state -0.214 +- 0.017 (q), -0.233 +- 0.026 (v); A-state -0.490 +- 0.016", "why": "The trained bias is of order lr, so decay lr*wd*b matches the per-step update lr at wd = 1/lr scale = n^1/4. The cell follows the lr cell, which B has right."},
{"id": "blocks.*.attn.proj.weight|init_std|width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "init branch output slope +0.001 +- 0.017 under both (inconclusive at init); trained branch: B -0.002 +- 0.028, A -0.313 +- 0.031", "why": "The proj input inherits the n^-1/4 scale of the value coordinates, so std n^-1/4 keeps the branch Theta(1) at init. Init alone cannot separate the claims; the cell is decided jointly with the qkv scheme, where A's branch shrinks after training."},
{"id": "blocks.*.attn.proj.weight|lr|width", "verdict": "B", "correct": "1/4", "confidence": "high", "measured": "B-state per-unit-lr dbranch(proj): init -0.248 +- 0.027, trained -0.253 +- 0.034", "why": "U acts on inputs with coordinates n^-1/4, so a Theta(1) change of the branch needs lr n^+1/4. A's 0 is self-consistent only with A's qkv init."},
{"id": "blocks.*.attn.proj.weight|eps_init|width", "verdict": "B", "correct": "-1/4", "confidence": "high", "measured": "|G_proj|_F at init: B-state -0.289 +- 0.028, A-state -0.039 +- 0.028", "why": "|G| = |delta_out| * |y| = n^-1/2 * n^1/4 = n^-1/4 under the correct qkv init. The measured slope matches."},
{"id": "blocks.*.attn.proj.weight|eps_trained|width", "verdict": "B", "correct": "-1/4", "confidence": "medium", "measured": "B-state trained |G| -0.179 +- 0.035, |M| -0.190 +- 0.036 (80 steps |M| -0.283 +- 0.052)", "why": "The trained proj input stays n^-1/4 per coordinate and the backward signal n^-1, so the scale is unchanged from init. The 30-step slope lies between the claims but nearer -1/4, and the 80-step |M| matches it."},
{"id": "blocks.*.attn.proj.weight|wd|width", "verdict": "B", "correct": "-1/4", "confidence": "high", "measured": "B-state trained: decay effect on branch -0.002 +- 0.029 vs update per lr -0.253 +- 0.034 (wd -0.25)", "why": "Decay moves the Theta(1) branch output by lr*wd, while the update moves it by lr*n^-1/4, so wd scales as n^-1/4. A's 0 goes with A's lr of 0."},
{"id": "patch_embed.weight|eps_init|depth", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "|G|_F vs depth: step 1 -0.482 +- 0.015, step 2 -0.376 +- 0.016, step 4 -0.215 +- 0.020, step 8 -0.159 +- 0.024", "why": "Only the class token is read, so patch tokens get gradient solely through L attention branches of size 1/L whose random Jacobians add incoherently at init, giving L^-1/2. It drifts to the agreed trained value 0 within a few steps, but the from-initialisation scale is A's."},
{"id": "patch_embed.bias|eps_init|depth", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "rms bias grad vs depth: step 1 -0.497 +- 0.030, step 2 -0.386 +- 0.026, step 4 -0.203 +- 0.032, step 8 -0.159 +- 0.037", "why": "Same mechanism as the weight: the bias gradient is the patch-token gradient, an incoherent sum of L terms of size 1/L at init. The class-token control gives +0.012 +- 0.024, confirming the effect is specific to the patch path."}
]}
```
