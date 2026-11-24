I tested 26 cells. Three are falsified, three more fail at low confidence, three are inconclusive, and the other 17 hold.

**Falsified:**
- **`blocks.*.mlp.fc2.bias` lr in width:** claimed 1/2, the evidence supports 0.
- **`blocks.*.mlp.fc1.bias` eps_init in width:** claimed −1/2, the evidence supports −1.
- **`blocks.*.mlp.fc1.weight` wd in depth:** claimed −1/2, the evidence supports 0.

**Fail at low confidence:** eps_trained in width for `ls1.gamma`, `ls2.gamma` and `norm.weight`. The measured slope is about −3/4 against the claimed −1.

**Inconclusive:** `patch_embed.weight` eps_trained in width and in depth, and `fc2.weight` eps_trained in depth.

**Setup.** Every cell was measured on the given source with all the claimed exponents applied to the whole model. The base values were Muon lr 0.02, AdamW lr 0.005, wd 0.1 and a tiny eps. The data was 10 class prototypes plus noise, batch 4. Two width cells the claim leaves open (qkv and proj) were filled with the standard values: init −1/2, lr 0, eps 0, wd 0.

| sweep | sizes | seeds | training steps |
|---|---|---|---|
| width | 32, 64, 128, 256, 512 | 4 | 30 |
| width (long) | 64 to 1024 | 5 | 100 |
| depth | 1, 2, 4, 8, 16 (width 64) | 4 | 30 |
| depth (long) | 2 to 32 | 4 | 150 |

Slopes are pooled log-log least-squares fits with their standard errors. Depth-sweep measurements are taken on the middle block.

**What each test measures:**
- **lr:** the change in the output of the layer P feeds, after one optimizer step on P alone. It should not move with size; the change in the stream at the block's output should go as 1/L along depth.
- **eps:** the quantity eps is added to. For Muon matrices this is ‖M‖_F; for AdamW parameters it is the RMS of sqrt(v̂). It is taken at step 1 for eps_init and at step 31 for eps_trained.
- **wd:** the ratio of the decay's effect on the layer output to the update's effect, in the trained state. It should be flat.

The supported exponent is the claimed exponent minus the measured slope.

**Reliability caveats:**
- **The 100- and 150-step checkpoints are not usable for gradient scales.** By then the loss is about 0.01 or lower and depends on size, so gradients there mostly track the loss. I use them only for the update-size results; eps_trained comes from step 31.
- **One update-size measurement is trivially pinned.** For an AdamW bias, one step changes each coordinate by exactly lr. So the fc2.bias lr result follows directly from the definition; the evidence that it matters is that the trained bias grows with width.

## Measurements and reasoning

**1. `fc2.bias` lr in width.** This bias is added straight to the MLP branch output. AdamW changes each coordinate by about lr per step, so a correct lr gives a size-independent change; with the claimed lr the change grows as n^{+1/2}. The claim is inconsistent with `proj.bias`, which plays the same role and is claimed at 0.
- Change in the fc2 output per step: slope +0.50±0.00 at init, +0.58±0.03 at step 30, +0.69±0.07 at step 100.
- The trained bias itself grows as n^{+0.43} to n^{+0.50}, which breaks stability as width grows.

**2–3. `fc1.bias` eps.** My derivation: the gradient per coordinate is gelu′ × fc2ᵀδ, which is about 1/n both at init and after training. So eps_init and eps_trained should both be −1.
- Step 1: −1.03±0.05, and −0.96±0.04 in the long run. The claimed −1/2 is ruled out.
- Step 31: −0.93±0.04. Step 101: −0.98±0.06. The claimed eps_trained of −1 holds.

**4–5. Hidden-matrix wd in depth.** For both fc1 and fc2 the decay effect is lr·wd·Wx and the update effect is lr·Ux. Neither depends on L, because the input is LayerNorm output and lr is constant in depth, so wd should be 0.
- fc1, with the claimed −1/2: decay/update ratio slope −0.64±0.02. The extra −0.14 is an upward drift in fc1's update size, +0.19±0.03, that hasn't settled yet.
- fc2, claimed 0: −0.02±0.03. It holds.

**6–8. LayerScale along depth.**
- Init −1: each block's change to the stream at init goes as −1.02±0.01. The alternative of 0 would give 0.
- lr −1: change in the LayerScale output per step is −1.02±0.03 at init and −1.08±0.03 at step 30.
- wd +1: decay/update ratio −0.03±0.01 for ls1 and +0.16±0.06 for ls2, both near 0. Keeping the gain at 0 would give −1.
- All three hold.

**9–11. eps_trained for gains (claimed −1).** My derivation gives 1/n: the stream gradient is about 1/n per coordinate and the input to the gain is order one.
- At step 1 everything sits at −1.00±0.04.
- At step 31, `norm.weight` is −0.81±0.04. Its local slopes in the long run are −0.77, −0.75, −0.77, −0.80, across every doubling from 64 to 1024. `ls1.gamma` is −0.74±0.03 and `ls2.gamma` −0.69±0.06.
- `norm.bias` stays at −0.99±0.02.
- The steeper fall shows up only for gains, where the gradient is the product of the stream gradient and an aligned input, and in both training lengths. I have no derivation for −3/4, so I mark these falsified with low confidence. The supported value is "about −3/4, measured".

**12–15. `head.weight` in width.**
- **Init −1:** with it, init logits shrink as n^{−0.54} and stay flat after training. With the alternative n^{−1/2}, logits after training grow as n^{+0.30±0.03} at step 10 and n^{+0.18±0.04} at step 30, which breaks stability. So −1 holds.
- **lr −1/2:** change in logits per step +0.06±0.03. It holds.
- **eps +1/2:** ‖G‖_F goes as +0.50±0.00 at step 1 and +0.51±0.02 at step 31. It holds.
- **wd +1/2:** decay/update ratio +0.01±0.04. It holds.

**16–21. Embeddings in width.**
- **patch_embed lr 1/2:** change in its output per step +0.02±0.01. It holds.
- **patch_embed wd −1/2:** decay/update ratio +0.01±0.02. It holds.
- **cls_token lr 1/2:** −0.00±0.00. It holds.
- **pos_embed eps_init −1/2:** −0.51±0.03. It holds.
- **patch_embed eps_trained −1/2:** −0.37±0.04 at step 31. That is about three standard errors from the claim, with noisy local slopes (−0.30, −0.41, −0.42, −0.32), so it is inconclusive.
- **patch_embed eps_trained in depth (claimed 0):** at init the slope is −0.51±0.04. This matches my derivation: the patch tokens get gradient only through attention, and the blocks' independent contributions add as √L·(1/L). At step 31 it is −0.16±0.03, with local slopes −0.32, −0.16, −0.22, +0.08 heading toward 0. Training does seem to make the contributions add coherently, which is what the claim needs. But the slope is not at 0 yet, so it stays inconclusive. The matching eps_init depth cell (−1/2 by my measurement) isn't claimed.

**22–26. Other cells.**
- **`fc1.weight` init −1/2:** the fc1 output RMS at init goes as −0.01±0.00. An init exponent of 0 would give +0.5. It holds.
- **`qkv.weight` lr in depth (0):** change in its layer output −0.03±0.01, change in the block output −1.10±0.03. It holds.
- **`qkv.weight` eps_init in depth (−1):** −0.98±0.05. It holds.
- **`norm1.weight` eps_init in depth (−1):** −0.96±0.05. It holds.
- **`norm2.weight` eps_init in width (−1):** −1.01±0.05. It holds.
- **`fc2.weight` eps_trained in depth (−1):** −1.34±0.07. That decomposes into the gain's −1.02 plus an extra fall of about −0.2 to −0.3 in the stream gradient, which is flattening out. The cls-token gradient's local slopes go −0.25, −0.03, −0.08, +0.04. So it is inconclusive, leaning toward the claim.

Every run stayed stable. Init stream RMS was flat in width (−0.01) and in depth (−0.00), and loss improved or held as size grew.

```json
{"cells": [
{"id": "blocks.*.mlp.fc2.bias|lr|width", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "fc2-output change per step +0.50+-0.00 (init), +0.58+-0.03 (t30), +0.69+-0.07 (t100); bias size +0.43+-0.02", "confidence": "high", "why": "The AdamW update moves each bias coordinate by about lr, so the claimed lr makes the branch change grow like sqrt(n) and the trained bias grows with width. It is also inconsistent with proj.bias, which plays the same role and is claimed at 0."},
{"id": "blocks.*.mlp.fc1.bias|eps_init|width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "-1.03+-0.05 (step 1); -0.96+-0.04 (long run)", "confidence": "high", "why": "At init the per-coordinate gradient is gelu' times fc2^T delta, about 1/n, like every other bias. Measured -1 at step 1, clearly separated from -1/2."},
{"id": "blocks.*.mlp.fc1.bias|eps_trained|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.93+-0.04 (t31); -0.98+-0.06 (t101)", "confidence": "medium", "why": "The trained per-coordinate gradient stays at about 1/n. Clearly separated from -1/2."},
{"id": "blocks.*.mlp.fc1.weight|wd|depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "decay/update ratio slope -0.64+-0.02 under the claimed scaling (fc2.weight comparator at wd 0: -0.02+-0.03)", "confidence": "high", "why": "Neither the decay effect lr*wd*Wx nor the update effect lr*Ux depends on L, because lr is 0 in depth and the input is LayerNorm output. The ratio falls like L^-1/2 under the claim, so wd should be L^0, as for fc2."},
{"id": "blocks.*.mlp.fc2.weight|wd|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "-0.02+-0.03", "confidence": "high", "why": "The decay/update ratio is flat in depth. Alternatives of +-1/2 would give +-0.5."},
{"id": "blocks.*.ls1.gamma|init_std|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "per-block stream change at init -1.02+-0.01", "confidence": "high", "why": "Each block changes the stream by Theta(1/L) at init. A constant LayerScale would give slope 0."},
{"id": "blocks.*.ls1.gamma|lr|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "LayerScale output change per step -1.02+-0.03 (init), -1.08+-0.03 (t30)", "confidence": "high", "why": "The AdamW step moves gamma by about lr, so lr ~ 1/L keeps each block's change at 1/L. An lr exponent of 0 would give slope 0."},
{"id": "blocks.*.ls2.gamma|wd|depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio +0.16+-0.06 (ls1: -0.03+-0.01)", "confidence": "medium", "why": "Decay effect over update effect is about wd*gamma ~ wd/L, which is flat when wd ~ L. A wd exponent of 0 would give -1."},
{"id": "blocks.*.ls1.gamma|eps_trained|width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "about -3/4 (measured)", "measured": "-0.74+-0.03 (t31); -0.69+-0.06 (t101); step 1: -1.04+-0.04", "confidence": "low", "why": "After training, the gain gradient (stream gradient times aligned branch output) falls more slowly than 1/n, at the same rate in both training lengths. I have no clean theoretical exponent, and the long run is confounded by loss that changes with size."},
{"id": "norm.weight|eps_trained|width", "claimed": "-1", "verdict": "FALSIFIED", "supported": "about -3/4 (measured)", "measured": "-0.81+-0.04 (t31); -0.77+-0.03 (t101, local slopes -0.77,-0.75,-0.77,-0.80)", "confidence": "low", "why": "The step-1 slope is -1.00, but the trained gain gradient is steady at about -0.78 across five width doublings, while norm.bias stays at -1. The exponent is empirical, not derived."},
{"id": "norm.bias|eps_trained|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.99+-0.02 (t31)", "confidence": "high", "why": "The bias gradient equals the stream gradient, about 1/n, before and after training."},
{"id": "head.weight|init_std|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "init logits -0.57+-0.09, after training flat (+0.01 at t10); alternative -1/2: trained logits +0.30+-0.03 (t10)", "confidence": "medium", "why": "Init std n^-1/2 is stable at init but logits then grow with width after training. Init 1/n keeps them O(1)."},
{"id": "head.weight|lr|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "logit change per step +0.06+-0.03", "confidence": "high", "why": "The Muon update has spectral norm about 1 and acts on a feature of norm sqrt(n), so lr ~ n^-1/2 gives an O(1) logit change. Alternatives of 0 or -1 give +-0.5."},
{"id": "head.weight|eps_init|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "+0.50+-0.00 (step 1); +0.51+-0.02 (t31)", "confidence": "high", "why": "The Frobenius norm of the gradient scales with the feature norm, sqrt(n)."},
{"id": "head.weight|wd|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "+0.01+-0.04", "confidence": "high", "why": "The decay/update ratio is flat. wd = n^0 would give -0.5."},
{"id": "patch_embed.weight|lr|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "output change per step +0.02+-0.01 (t30)", "confidence": "high", "why": "The fixed fan-in of 48 means the unit-spectral update spreads over n outputs, so lr ~ sqrt(n). Alternative 0 gives -0.5."},
{"id": "patch_embed.weight|wd|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "+0.01+-0.02", "confidence": "high", "why": "lr grows like sqrt(n) while the weight's output stays O(1), so wd ~ n^-1/2 balances decay against the update. The ratio is flat."},
{"id": "patch_embed.weight|eps_trained|width", "claimed": "-1/2", "verdict": "INCONCLUSIVE", "supported": "-1/2 to -3/8", "measured": "-0.37+-0.04 (t31); step 1 -0.53+-0.04", "confidence": "low", "why": "Same trained-regime drift as the gains, about 3 standard errors from the claim with noisy local slopes. Neither confirmed nor ruled out."},
{"id": "patch_embed.weight|eps_trained|depth", "claimed": "0", "verdict": "INCONCLUSIVE", "supported": "0 (trending); init reading -1/2", "measured": "t31 -0.16+-0.03 (local -0.32,-0.16,-0.22,+0.08); step 1 -0.51+-0.04", "confidence": "low", "why": "At init the patch-token gradient adds over blocks as sqrt(L)/L. Training makes the contributions coherent, and the slope moves toward the claimed 0 but has not reached it by L=32."},
{"id": "cls_token|lr|width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "-0.00+-0.00", "confidence": "high", "why": "Muon gives a unit-norm column with entries about n^-1/2, so lr ~ sqrt(n) gives an O(1) coordinate change."},
{"id": "pos_embed|eps_init|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "-0.51+-0.03", "confidence": "high", "why": "The Frobenius norm of the gradient is the norm of n stream-gradient coordinates of size about 1/n, so it scales as n^-1/2."},
{"id": "blocks.*.mlp.fc1.weight|init_std|width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "fc1 output RMS at init -0.01+-0.00", "confidence": "high", "why": "A fan-in of n needs std n^-1/2 for O(1) pre-activations. Alternative 0 gives +0.5."},
{"id": "blocks.*.attn.qkv.weight|lr|depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "layer output change -0.03+-0.01; block output change -1.10+-0.03", "confidence": "medium", "why": "Features inside the block keep learning at an O(1) rate while the change to the stream is about 1/L. Alternatives of +-1/2 would shift both slopes by 0.5."},
{"id": "blocks.*.attn.qkv.weight|eps_init|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.98+-0.05", "confidence": "high", "why": "The gradient passes through gamma ~ 1/L."},
{"id": "blocks.*.norm1.weight|eps_init|depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.96+-0.05", "confidence": "high", "why": "The gradient passes through gamma ~ 1/L."},
{"id": "blocks.*.norm2.weight|eps_init|width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.01+-0.05", "confidence": "high", "why": "The per-coordinate gradient is about 1/n at init."},
{"id": "blocks.*.mlp.fc2.weight|eps_trained|depth", "claimed": "-1", "verdict": "INCONCLUSIVE", "supported": "-1 (likely)", "measured": "-1.34+-0.07 (t31)", "confidence": "low", "why": "The extra fall below -1 is the stream gradient shrinking by about L^-0.2 to -0.3 on top of gamma's 1/L, and that shrinking is flattening out (cls-token local slopes trend toward 0). Not separated within L<=16."}
]}
```

Everything is in the scratchpad, `/tmp/claude-0/-home-user/3c7fcf80-b6f5-52ae-9b52-ebcfe2cc1f42/scratchpad`:
- `exp.py`: the model with claimed scalings, the optimizer, and the measurements
- `sweep.py`, `sweep2.py`, `sweep3.py`: the width, long-width and long-depth sweeps
- `ana.py`: the slope fits
- `headalt.py`: the head-init comparison
- `res_*.pkl`: the raw results
