## Result: three claimed exponents are falsified; the 21 other cells I tested hold

**Setup.** I ran the source `model.py` verbatim with the claimed scalings applied to the whole model. That means out_proj init is multiplied by 1/L, head init by (32/n)·L^½, and every parameter group gets the claimed lr. Width runs used n ∈ {32, 64, 128, 256}, plus {64, …, 512}, at L = 2. Depth runs used L ∈ {1, …, 16}, plus {2, …, 32}, at n = 64. Every point has 4 seeds (3 in the extended runs), and slopes are ordinary least-squares fits on per-seed log values ± standard error.

Each tested quantity was checked as follows:
- **lr cells:** apply one first-step Adam update (lr·g/|g|) to that parameter alone, then measure how much the output of the layer it feeds changes, and how much the block output and logits change.
- **eps cells:** the rms of √v̂ at step 1 (`eps_init`) and after 80 AdamW training steps (`eps_trained`).
- **wd cells:** in the trained state, R = |W·u| / |U·u|, where U is the Adam update direction. A correct wd exponent is −slope(R).

"fix" means the same runs with the head-init depth exponent set to 0 and the head.bias lr width exponent set to 0.

### Falsified cells

**`head.weight:init_std:depth` (claimed +1/2).** My derivation gives 0. The final RMSNorm already makes the head's input Θ(1) whatever the depth, so an extra √L factor goes straight into the logits.

| depth L (n = 64) | 1 | 2 | 4 | 8 | 16 | slope |
|---|---|---|---|---|---|---|
| init logit rms, claimed | 0.70 | 1.11 | 1.54 | 1.67 | 2.37 | **+0.41 ± 0.05** |
| init logit rms, exponent 0 | 0.70 | 0.79 | 0.77 | 0.59 | 0.59 | −0.09 ± 0.05 |
| max logit rms during training, claimed | 0.74 | 1.08 | 1.50 | 1.69 | 2.77 | |
| max logit rms during training, fix | 0.74 | 0.85 | 0.84 | 0.75 | 0.85 | |

This error spreads to other cells. Under the full claim, the one-step logit change from encoder.weight grows with depth (+0.49 ± 0.04), and so does the one from norm_f.weight (+0.56 ± 0.03). Every eps depth slope moves by about +0.8 to +1. For example, inner-parameter step-1 √v̂ goes from about −0.9 to about +0.1, and encoder √v̂ is +0.8 instead of 0. I judged the other cells with this one error corrected.

**`head.bias:lr:width` (claimed +1/2).** My derivation gives 0: the bias adds directly to the logits, and its gradient is O(1). After one step on head.bias alone, the logit change has slope **+0.500 ± 0.000** across width. That is exactly the claimed lr, so the claimed scaling makes the logit change grow as √n.

**`blocks.*.mixer.conv_x.bias:eps_trained:depth` (claimed −3/2).** My derivation gives −1. The bias gradient is a sum of ∂L/∂(conv output), which is of order 1/(nL) both at init and in the trained regime, so nothing produces an extra 1/√L.

| measurement of √v̂ | slope over L |
|---|---|
| trained, fix, L = 2…32 | **−0.89 ± 0.03** |
| trained, fix, L = 1…16 | −0.73 ± 0.04 |
| step 1, fix, L = 2…32 | −0.91 ± 0.09 |

The slope moves toward −1 as the small-L points are dropped, and it is about 20 standard errors from −3/2. All other inner-block parameters show the same slope (−0.87 to −0.93), so conv_x.bias is not a special case.

### Cells that hold

| cell | claimed | measurement | slope | competing exponent would give |
|---|---|---|---|---|
| out_proj:init_std:depth | −1 | block output rms at init | −0.995 ± 0.003 | −1/2 → −0.5 |
| out_proj:lr:depth | −1 | Δ block output after one step | −1.003 ± 0.015 | 0 → 0 |
| out_proj:lr:width | −1 | Δ block output after one step | −0.075 ± 0.018 | 0 → +1 |
| out_proj:wd:depth | 1 | R | −0.96 ± 0.06 | 0 → 0 |
| out_proj:wd:width | 1 | R | −0.91 ± 0.09 | 0 → 0 |
| out_proj:eps_trained:depth | 0 | √v̂ trained, L = 2…32 | +0.08 ± 0.02 | −1 |
| x_proj:lr:width | −1 | Δ x_proj output | −0.033 ± 0.008 | 0 → +1, −1/2 → +0.5 |
| x_proj:lr:depth | 0 | Δ x_proj output / Δ block output | −0.007 / −0.96 | |
| z_proj:wd:width | 1 | R | −1.06 ± 0.05 | 0 → 0 |
| z_proj:wd:depth | 0 | R | −0.005 ± 0.04 | |
| B_proj:lr:width | −1 | Δ B_proj output | −0.043 ± 0.014 | 0 → +1 |
| conv_x.weight:lr:width | 0 | Δ conv output | +0.012 ± 0.007 | |
| conv_x.bias:eps_init:depth | −1 | √v̂ at step 1 | −0.91 ± 0.09 | |
| A_log:lr:depth | 0 | Δ SSD output y | −0.18 ± 0.18 | −1 → −1 |
| dt_bias:eps_trained:depth | −1 | √v̂ trained | −0.93 ± 0.04 | |
| D:eps_trained:width | −1 | √v̂ trained | −0.93 ± 0.03 | |
| mixer.norm.weight:eps_trained:width | −1 | √v̂ trained | −0.95 ± 0.03 | |
| blocks.norm.weight:eps_init:depth | −1 | √v̂ at step 1 | −0.93 ± 0.08 | |
| encoder.weight:lr:width | 0 | Δ encoder output | −0.005 ± 0.034 | |
| encoder.weight:eps_trained:width | −1 | √v̂ trained, n = 64…512 | −1.07 ± 0.03 | |
| norm_f.weight:eps_init:width | −1 | √v̂ at step 1 | −1.17 ± 0.15 | |
| head.weight:eps_trained:width | 0 | √v̂ trained | −0.10 ± 0.03 | −1 |
| head.weight:wd:width | 1 | R | −0.96 ± 0.13 | |

Some of these slopes are a little off for reasons I could identify:
- **Width eps slopes at step 1 are about −1.1 to −1.2.** This is a small-width effect. Under the 1/n head init the init logits fall as n^−½, so the residual still shrinks with width at these sizes. The trained values over n = 64…512 sit near −1.05.
- **Depth slopes start out shallow.** At L = 1 the block's contribution to the stream is about the same size as the encoder's, which raises the final-norm rms from 1.0 to 1.38. Fits over L = 2…32 move toward −1.
- **Not part of the claim:** the eps width exponent of B_proj and conv_B is about −1/2 at init and about 0 after training. Trained slopes of −0.32 and −0.24 are on the way there. These cells were not listed, so I didn't judge them.

The scripts and the raw JSON results are in `/tmp/claude-0/-home-user/b94f3a9d-f910-5b85-9d25-22e3d975256e/scratchpad/m/`.

```json
{"cells": [
{"id": "head.weight:init_std:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "init logit rms slope +0.41+-0.05 (claim) vs -0.09+-0.05 (exponent 0)", "confidence": "high", "why": "norm_f makes the head input Theta(1) at every depth, so an extra L^1/2 in the head init makes logits grow as sqrt(L), which breaks stability at fixed width. In training, max logit rms rose from 0.74 to 2.77 over L=1..16 under the claim and stayed flat with exponent 0."},
{"id": "head.bias:lr:width", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "one-step dlogits slope +0.500+-0.000", "confidence": "high", "why": "The bias adds directly to the logits and Adam's first step moves it by lr, so the logit change scales exactly as the lr. A size-independent logit change needs a width-independent lr."},
{"id": "blocks.*.mixer.conv_x.bias:eps_trained:depth", "claimed": "-3/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "trained sqrt(v) slope -0.89+-0.03 (L=2..32); -0.73+-0.04 (L=1..16)", "confidence": "high", "why": "The bias gradient is a sum of dL/d(conv out), which is Theta(1/(nL)) both at init and in the trained regime because out_proj scales as 1/L. The slope moves toward -1 as small L is dropped, matches every other inner parameter, and is about 20 se from -3/2."},
{"id": "blocks.*.mixer.conv_x.bias:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "step-1 sqrt(v) slope -0.91+-0.09", "confidence": "medium", "why": "The init gradient passes through out_proj, whose init scales as 1/L, giving 1/L. The remaining shortfall comes from the small-L final-norm rms."},
{"id": "blocks.*.mixer.out_proj.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "block-output rms slope -0.995+-0.003", "confidence": "high", "why": "Each block adds Theta(1/L) at init as criterion 3 requires. The 1/sqrt(L) alternative would give a slope of -0.5."},
{"id": "blocks.*.mixer.out_proj.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step d(block out) slope -1.003+-0.015", "confidence": "high", "why": "One out_proj step changes its block's output by Theta(1/L). A depth-independent lr would give a slope of 0, which is a Theta(1) change per block."},
{"id": "blocks.*.mixer.out_proj.weight:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "R=|Wu|/|Uu| slope -0.96+-0.06", "confidence": "high", "why": "The trained W.u is about 1/L while the update direction U.u is depth-independent, so wd must grow as L to keep decay matched to the update."},
{"id": "blocks.*.mixer.out_proj.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "R slope -0.91+-0.09 (n=64..512)", "confidence": "medium", "why": "Decay of a hidden matrix acts on Theta(1) outputs while the aligned update scales as n per unit lr. A wd exponent of 0 would give an R slope of 0."},
{"id": "blocks.*.mixer.x_proj.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step d(x_proj out) slope -0.033+-0.008", "confidence": "high", "why": "The feature change is size-independent with lr proportional to 1/n. An lr exponent of 0 or -1/2 would give slopes of +1 or +0.5."},
{"id": "blocks.*.mixer.z_proj.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "R slope -1.06+-0.05", "confidence": "high", "why": "The trained W.u is Theta(1) while U.u scales as n. Keeping lr*wd fixed therefore means wd proportional to n."},
{"id": "blocks.*.mixer.z_proj.weight:wd:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "R slope -0.005+-0.04", "confidence": "high", "why": "Inner matrices have a depth-independent lr and Theta(1) activations, so the ratio of decay to update does not depend on L."},
{"id": "blocks.*.mixer.B_proj.weight:lr:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "one-step d(B_proj out) slope -0.043+-0.014", "confidence": "high", "why": "Fan-in n with an aligned update gives a change of lr*n, so lr must scale as 1/n. An lr exponent of 0 would give a slope of +1."},
{"id": "blocks.*.mixer.conv_x.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step d(conv out) slope +0.012+-0.007", "confidence": "high", "why": "The taps act per channel with a fixed fan-in of 4, so a Theta(1) lr gives a Theta(1) change in the output."},
{"id": "blocks.*.mixer.A_log:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step dy slope -0.18+-0.18; d(block out) -1.17+-0.17", "confidence": "medium", "why": "The decay rate changes y by a depth-independent amount and the block output by about 1/L. The measurement is noisy but well separated from -1."},
{"id": "blocks.*.mixer.dt_bias:eps_trained:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained sqrt(v) slope -0.93+-0.04", "confidence": "medium", "why": "The per-head gradient sums a fixed number of channels of dL/dy, which is Theta(1/(nL)). The measured slope is close to -1."},
{"id": "blocks.*.mixer.D:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained sqrt(v) slope -0.93+-0.03", "confidence": "high", "why": "Each channel's gradient is x times dL/dy, which is Theta(1/n). An exponent of 0 is excluded."},
{"id": "blocks.*.mixer.norm.weight:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained sqrt(v) slope -0.95+-0.03", "confidence": "high", "why": "The gain's gradient is out_proj^T times the stream gradient, which is Theta(1/n)."},
{"id": "blocks.*.norm.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "step-1 sqrt(v) slope -0.93+-0.08 (L=2..32)", "confidence": "medium", "why": "The pre-norm gain's gradient flows back through the mixer and carries out_proj's 1/L. The shallow part of the slope comes from small L."},
{"id": "blocks.*.mixer.out_proj.weight:eps_trained:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "trained sqrt(v) slope +0.08+-0.02 (L=2..32)", "confidence": "medium", "why": "The gradient is the stream gradient, about 1/n, times a normalized input, so it has no L factor. The small positive slope comes from the final-norm rms shrinking at small L."},
{"id": "encoder.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step d(enc out) slope -0.005+-0.034", "confidence": "high", "why": "The fan-in is fixed at 3, so a Theta(1) lr gives a Theta(1) change in the output."},
{"id": "encoder.weight:eps_trained:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "trained sqrt(v) slope -1.07+-0.03 (n=64..512)", "confidence": "high", "why": "The stream gradient comes through the 1/n head and is Theta(1/n)."},
{"id": "norm_f.weight:eps_init:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "step-1 sqrt(v) slope -1.17+-0.15", "confidence": "medium", "why": "The gradient is W_head^T times the logit gradient, which is about 1/n. The extra steepness comes from the init residual shrinking as the n^-1/2 init logits fade."},
{"id": "head.weight:eps_trained:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "trained sqrt(v) slope -0.10+-0.03", "confidence": "high", "why": "The gradient is the residual times a normalized feature, both Theta(1). An exponent of -1 is far from the measurement."},
{"id": "head.weight:wd:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "R slope -0.96+-0.13", "confidence": "medium", "why": "The trained logits are Theta(1) while U.u scales as n, so wd must scale as n. An exponent of 0 would give an R slope of 0."}
]}
```
