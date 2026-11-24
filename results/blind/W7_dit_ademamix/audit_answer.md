I tested 20 cells. Three are wrong, one is a convention choice, and the other 16 survived measurement that ruled out the nearest alternative.

**What the claim gets wrong**
- **`y_embedder.weight` init_std, depth: +1/2 should be 0.** The conditioning vector c is just the class embedding at init, so this makes c, and every adaLN update, grow like √L. Every early depth effect I saw goes away when I set it to 0.
- **`final_layer.linear.bias` lr, depth: −1/2 should be 0.** One step on this bias changes the output by exactly its lr. The claim makes that shrink as L^−0.50±0.00, while every other parameter's one-step effect stays flat in L.
- **`blocks.*.attn.mha.out_proj.bias` one_minus_beta1, duration: −1/2 should be −1.** It is the only exception in a table that otherwise has −1 everywhere. With −1/2 the momentum memory no longer stays a fixed fraction of the run, and the trajectory noise grows with D (slope +0.15). With −1 it stays flat (0.00).

**The convention choice**
- **`in_proj_weight` init −3/4 (with lr −5/4)** is one of two defensible answers. Because q, k and v share one tensor, shrinking q and k to keep attention logits O(1) also shrinks v. At init q and v measure n^−0.25: they shrink as width grows, which the "no collapse at init" rule forbids. The claim protects the logits and uses out_proj (init −1/4) to compensate. The other reading, init −1/2 and lr −1, keeps q, k, v Θ(1) at init but lets the logits grow (I measured +0.32 to +0.40). I'd pick the claim's version.

**Two side effects of the y_embedder error**
- Under the full claim, the eps_init depth slope for the block adaLN weights is −0.51 and for the final adaLN weight +0.45. After I fix the y init depth they are −0.95 and +0.01, matching the claimed −1 and 0. I graded those two cells as holding once the y error is fixed.
- The final output bias, if decayed, follows its lr error: the weight-decay balance slope in depth is +0.52, not 0.

**How I measured**
- Setup: the source model with every claimed init and lr scaling applied, AdEMAMix written to the case's update rule, 3 seeds. Width 32 to 256 (512 for weight decay); depth 1 to 8 at width 64.
- Measurements (log-log slope ± standard error, after T = 5 and T = 300 steps):
  - for eps, the RMS of √v̂ at steps 3–6 and after 300 steps;
  - for lr, the change in each layer's output and in the model output from one sign-aligned step on that parameter alone;
  - for weight decay, the ratio |U·x| / |P·x|, which sets the wd needed to balance decay against the update.
- The batch and duration cells don't need the network, so I used a toy: 20,000 independent scalars running the same AdEMAMix in the given noise-dominated regime. Its gradient is a mean that flips sign at mid-run plus noise of size σ/√B, with all coefficients scaled jointly by the claim.

The first toy run gave confounded slopes. The case's base ratio of 1/2 per example made the mean gradient show up in v, so the run wasn't noise-dominated. I reran at a ratio of 0.02 to keep it noise-dominated, and the numbers below are from that run.

| cell | claimed | measured (claim applied) | nearest alternative, measured | verdict |
|---|---|---|---|---|
| y_embedder.weight:init_std:depth | 1/2 | early c rms +0.25±0.03; one-step Δgate (block adaLN weight) +0.19±0.04; final adaLN Δout +0.27±0.04 | with 0: +0.03, +0.02±0.04, +0.05±0.06 | FALSIFIED → 0 |
| final_layer.linear.bias:lr:depth | −1/2 | one-step Δout −0.50±0.00 (all other parameters ≈ 0) | with 0: 0 by construction | FALSIFIED → 0 |
| out_proj.bias:one_minus_beta1:duration | −1/2 | toy trajectory sd +0.155±0.014; lag drift at 60% of the run +0.020±0.003 | with −1: 0.003±0.002, 0.000 | FALSIFIED → −1 |
| in_proj_weight:lr:width | −5/4 | one-step Δ attention logits −0.04±0.10 (T=300), −0.15±0.05 (T=30) | −1 (init −1/2): +0.37±0.09, +0.32±0.04 | HOLDS |
| in_proj_weight:init_std:width | −3/4 | q −0.25±0.01, v −0.25±0.01 (shrink at init); trained logits flat | −1/2: logits +0.37 | CONVENTION |
| out_proj.weight:init_std:width | −1/4 | attention branch output at init +0.04±0.03 | −1/2: −0.21±0.03 | HOLDS |
| in_proj_weight:eps_init:width | −3/4 | −0.74±0.06 (trained: −0.73±0.04) | −1 or −1/2 both ≥ 4 se away | HOLDS |
| in_proj_weight:eps_init:depth | −1 | −0.95±0.06 | 0 | HOLDS |
| adaLN_modulation.1.weight:eps_init:depth | −1 | −0.51±0.02 under the claim; −0.95±0.02 with the y fix | — | HOLDS once y is fixed |
| final_layer.adaLN_modulation.1.weight:eps_init:depth | 0 | +0.45±0.03 under the claim; +0.01±0.03 with the y fix | — | HOLDS once y is fixed |
| final_layer.linear.weight:eps_init:width | 0 | +0.01±0.01 | −1 | HOLDS |
| t_embedder.mlp.2.weight:eps_trained:width | −1 | −0.95±0.04 | 0 | HOLDS |
| mlp.fc1.weight:wd:width | 1 | +0.96±0.03 (sign) / +1.01±0.08 (AdEMAMix), widths 64–512 | 0 | HOLDS |
| in_proj_weight:wd:width | 5/4 | +1.18±0.03 / +1.36±0.08 (widths 64–512; 1.13 at 32–256, rising) | 1 | HOLDS (medium confidence) |
| out_proj.weight:wd:depth | 1 | +0.92±0.03 / +1.07±0.06 | 0 | HOLDS |
| mlp.fc2.weight:lr:depth | −1 | one-step Δout +0.06±0.03 (T=5), +0.19±0.04 (T=300) | 0 would give about +1 | HOLDS |
| adaLN_modulation.1.weight:lr:width | −1 | one-step Δgate 0.00±0.02 / +0.00±0.03 | 0 would give +1 | HOLDS |
| x_embedder.weight:lr:width | 0 | one-step Δstream 0.00 / +0.02±0.01 | −1 | HOLDS |
| x_embedder.weight:lr:batch | 1/2 | toy trajectory sd +0.027±0.013, drift 0.000 | 1: sd +0.333±0.006 | HOLDS |
| x_embedder.weight:eps_init:batch | −1/2 | toy eps/√v̂ −0.005±0.001 | 0: +0.497±0.001 | HOLDS |

A few slopes away from the claim are worth knowing about:
- **Gate size with depth:** after 300 steps the trained gate RMS grows with depth at +0.28±0.04 even with the y fix. The stream and output stay flat, so I read it as early-training behaviour, not a falsification.
- **Output change with width:** some T=300 one-step output slopes in width sit at −0.2 to −0.3 with large error bars. That is inconclusive, not support for anything.
- **Two weaker fits:** `in_proj_weight` weight decay comes in at 1.18 to 1.36 against the claimed 5/4. The `fc2.weight` lr depth cell is anchored on the T=5 value (+0.06±0.03); its T=300 value is +0.19±0.04.

```json
{"cells": [
{"id": "y_embedder.weight:init_std:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "early c rms +0.25+-0.03; one-step dGate +0.19+-0.04 (0 with fix: +0.03, +0.02+-0.04)", "confidence": "high", "why": "c is the class embedding at init and feeds every adaLN linear through SiLU, so sqrt(L) init makes c and all adaLN updates grow as sqrt(L), violating stability and the 1/L-per-block rule. With exponent 0 every depth anomaly I saw disappears, including the eps_init depth slopes of the adaLN weights."},
{"id": "final_layer.linear.bias:lr:depth", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "one-step dOut -0.50+-0.00", "confidence": "high", "why": "One step on the output bias changes the output by exactly its lr and does not involve the blocks, so any depth exponent makes this parameter learn slower or faster than allowed. Every other parameter's one-step output effect is flat in L."},
{"id": "blocks.*.attn.mha.out_proj.bias:one_minus_beta1:duration", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "toy trajectory sd +0.155+-0.014 (claimed) vs +0.003+-0.002 (-1)", "confidence": "high", "why": "Under the given slow-memory regime the momentum memory in steps must be a fixed fraction of D/B steps, so 1-beta1 goes as B/D like every other parameter in the table. With D^-1/2 the memory fraction shrinks as D^-1/2 and the trajectory over the run changes with D."},
{"id": "blocks.*.attn.mha.in_proj_weight:lr:width", "claimed": "-5/4", "verdict": "HOLDS", "supported": "-5/4", "measured": "dLogits -0.04+-0.10 (T300), -0.15+-0.05 (T30); alternative -1: +0.37+-0.09", "confidence": "medium", "why": "With the 1/sqrt(head_dim) scale fixed, aligned q.k grows as d unless q and k are scaled down by n^-1/4. The one-step change of the logits is flat under the claim and grows as about n^0.37 under the standard muP alternative."},
{"id": "blocks.*.attn.mha.in_proj_weight:init_std:width", "claimed": "-3/4", "verdict": "CONVENTION", "supported": "-3/4 (alternative -1/2)", "measured": "q -0.25+-0.01, v -0.25+-0.01 at init; logits under -1/2 alternative grow +0.37", "confidence": "medium", "why": "The fused q/k/v tensor cannot keep both the trained attention logits O(1) and q, k, v Theta(1) at init: -3/4 favours the logits and compensates v through out_proj, -1/2 favours no collapse at init and lets the logits grow as n^1/2. I would pick -3/4."},
{"id": "blocks.*.attn.mha.out_proj.weight:init_std:width", "claimed": "-1/4", "verdict": "HOLDS", "supported": "-1/4", "measured": "branch output +0.04+-0.03 vs -0.21+-0.03 at -1/2", "confidence": "high", "why": "Because v shrinks as n^-1/4, out_proj must be n^1/4 larger than the usual 1/sqrt(n) to keep the attention branch output Theta(1). The measurement separates the two options clearly."},
{"id": "blocks.*.attn.mha.in_proj_weight:eps_init:width", "claimed": "-3/4", "verdict": "HOLDS", "supported": "-3/4", "measured": "-0.74+-0.06 (trained -0.73+-0.04)", "confidence": "high", "why": "The gradient reaching in_proj is dL/dx (1/n) back-propagated through the n^1/4-enlarged out_proj. The measured sqrt(v) slope matches at init and after training."},
{"id": "blocks.*.attn.mha.in_proj_weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.95+-0.06", "confidence": "high", "why": "The gradient reaches in_proj through out_proj, whose init and lr carry 1/L. The measured slope agrees and rules out 0."},
{"id": "blocks.*.adaLN_modulation.1.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.51+-0.02 under the full claim; -0.95+-0.02 with y init depth 0", "confidence": "medium", "why": "The adaLN gradient is dL/dmod (1/(nL)) times SiLU(c); under the claimed y init, c carries sqrt(L) early, which lifts the slope to -1/2. The cell is right once the y_embedder error is fixed."},
{"id": "final_layer.adaLN_modulation.1.weight:eps_init:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.45+-0.03 under the full claim; +0.01+-0.03 with y fix", "confidence": "medium", "why": "Same mechanism: its gradient is proportional to SiLU(c), which the faulty y init inflates as sqrt(L) during the first steps. With the y fix it is depth-independent, as claimed."},
{"id": "final_layer.linear.weight:eps_init:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.01+-0.01", "confidence": "high", "why": "The output-layer gradient is the Theta(1) output error times Theta(1) normalized features. It is flat, unlike hidden tensors at about -1."},
{"id": "t_embedder.mlp.2.weight:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.95+-0.04", "confidence": "high", "why": "dL/dc reaches c through adaLN weights of size 1/n and is Theta(1/n) per coordinate. The measured slope matches."},
{"id": "blocks.*.mlp.fc1.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.96+-0.03 (sign) / +1.01+-0.08 (AdEMAMix), widths 64-512", "confidence": "high", "why": "Matching lr*wd*|Wx| to the aligned update effect |Ux|, which is about n*lr, needs wd proportional to n. The measured ratio slope agrees."},
{"id": "blocks.*.attn.mha.in_proj_weight:wd:width", "claimed": "5/4", "verdict": "HOLDS", "supported": "5/4", "measured": "+1.18+-0.03 (sign) / +1.36+-0.08 (AdEMAMix), widths 64-512", "confidence": "medium", "why": "The update effect is n^-1/4 against an Wx scale of n^-1/4 per unit lr*wd, giving wd proportional to n^5/4. The two estimates straddle 5/4 and rise with width (1.13 at widths 32-256), so the fit is not yet asymptotic."},
{"id": "blocks.*.attn.mha.out_proj.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "+0.92+-0.03 / +1.07+-0.06", "confidence": "high", "why": "With lr proportional to 1/L and the branch output of order 1/L, balance requires lr*wd to be L-independent, so wd is proportional to L. The measurement agrees and excludes 0."},
{"id": "blocks.*.mlp.fc2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step dOut (all blocks) +0.06+-0.03 (T5), +0.19+-0.04 (T300)", "confidence": "medium", "why": "Each block's fc2 step moves the stream by 1/L, so stepping all L blocks gives a Theta(1) total. Exponent 0 would give a slope near +1."},
{"id": "blocks.*.adaLN_modulation.1.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dGate +0.00+-0.02 (T5) / +0.00+-0.03 (T300)", "confidence": "high", "why": "The input SiLU(c) is a Theta(1)-coordinate vector of size n, so a sign update of size lr changes the gate by about n*lr. lr proportional to 1/n keeps it flat."},
{"id": "x_embedder.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dStream -0.00+-0.00 (T5), +0.02+-0.01 (T300)", "confidence": "high", "why": "It is an input layer with fixed fan-in (16), so each embedding coordinate moves by Theta(lr). Flat, as claimed."},
{"id": "x_embedder.weight:lr:batch", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "toy trajectory sd +0.027+-0.013, drift 0.000 (linear rule: +0.333+-0.006)", "confidence": "high", "why": "In the noise-dominated regime Adam's normalized step has drift proportional to sqrt(B)*mean and noise of order 1 per step, so lr proportional to sqrt(B) over D/B steps keeps both drift and diffusion fixed. The toy trajectory is B-invariant under the claim and not under the linear rule."},
{"id": "x_embedder.weight:eps_init:batch", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "eps/sqrt(v) slope -0.005+-0.001 (eps fixed: +0.497+-0.001)", "confidence": "high", "why": "sqrt(v) tracks the step noise, which is proportional to B^-1/2 when noise dominates. eps proportional to B^-1/2 keeps the ratio fixed at init and later."}
]}
```

The scripts are in `/tmp/claude-0/-home-user/0f554683-516c-57bb-bb3b-35714e8c6b43/scratchpad/w/` (`harness.py`, `exp_eps.py`, `exp_step.py`, `exp_wd.py`, `exp_init.py`, `exp_bd.py`), with raw outputs in the `*.txt` files there.
