Three claimed cells are wrong, a measured slope backs the claim on 18 cells, and 4 cells are inconclusive.

- **`blocks.*.mlp.fc1.weight` init_std, depth:** should be 0, not +1/2.
- **`blocks.*.attn.qkv.bias` lr, depth:** should be 0, not +1/2.
- **`norm.weight` eps_trained, width:** should be −1, not −1/2.

The fc1 error also knocks out two eps cells inside the claim's own table. The fc2-weight and norm2-weight eps depth exponents (−2 and −1) only hold once fc1's init is fixed.

## Setup

- **Model:** the source model, unchanged. Matrices use Shampoo with inverse fourth roots, everything else uses Adam with the stated betas. The claimed init, lr and wd exponents are applied to every parameter. For the qkv and proj weights, the table gives no width init or lr exponent, so I used my own derivation: init −1/2, lr 0.
- **Base constants:** matrix lr 0.02, Adam lr 0.01, wd 0.1.
- **Training:** 10 steps on one fixed batch, so updates and inputs line up as in the trained regime.
- **Sweeps:** width 32, 64, 128, 256 at depth 1; depth 1, 2, 4, 8, 16 at width 64. 3 seeds each, double precision.
- **Fits:** log-log slope with its standard error, about 12–15 points per fit.

**What I measured:**
- activation scale (RMS of coordinates) at init and after training;
- the size of the quantity each eps is added to, at step 1 and at step 10. For Adam that is √v̂; for Shampoo it is the mean of the top-r eigenvalues of the Gram statistic L. Either way the slope reads directly as the eps exponent;
- one step on a single parameter (block 0), measured as the change in that layer's output and in the logits;
- the decay-to-update ratio of those output changes.

A second run along depth replaced the claimed fc1 init depth and qkv.bias lr depth with 0 ("alt" below).

**Two departures from the spec:**
- **Inverse roots are recomputed every step, not every 10.** With the 10-step refresh, stale roots amplified new gradient directions by roughly eps^(−1/4): the patch embedding output went from 0.14 to 21 within 8 steps. The task's premise ("diagonal in the eigenbases, no fresh direction for a cached root to amplify") excludes that case, so refreshing every step is how I made the run follow it.
- **Shampoo's eps is set to 1e−6 × λ_max.** That keeps eps from distorting the update. The eps cells are judged only on the size of the quantity eps is added to, which this doesn't affect.

**Derivation used for the predictions.** Shampoo's update has unit singular values on the gradient's directions, whatever the gradient's size. So a matrix's lr must follow √(fan_out/fan_in) (spectral μP), with no depth factor, because each branch is already scaled by its LayerScale γ ∝ 1/L. Adam is invariant to gradient scale too, so vector lrs carry no depth factor except γ's own. Per-coordinate gradient sizes:
- residual stream: about 1/n (the head init is about 1/n);
- inside a block: about 1/(nL), because of the γ factor;
- γ itself: about 1/n.

For a matrix, eps is compared to s² = (√(f_in·f_out)·|δ|)²:
- block matrices: 1/L², so width 0 and depth −2;
- embeddings: 1/n, so width −1;
- head: n, so width +1.

## Measurements

The "claim predicts" column is the slope expected if the claimed exponent is right; "alternative predicts" gives the slope under the nearest plausible other exponents.

| Cell | Quantity measured | Claim predicts | Alternative predicts | Measured slope |
|---|---|---|---|---|
| **fc1.weight init_std, depth** | fc1 pre-activation RMS at init | +0.5, which breaks stability | 0 | claim run **+0.504 ± 0.005**; alt +0.006 ± 0.008. After training, claim run still +0.463 |
| **qkv.bias lr, depth** | change in qkv output from one bias step | +0.5, which breaks stability | 0 | claim run **+0.490 ± 0.011**; alt −0.023 ± 0.016 |
| **norm.weight eps_trained, width** | √v̂ at step 10 | −0.5 | −1 | **−0.968 ± 0.030** (step 1: −1.109 ± 0.066) |
| fc1.weight init_std, width | fc1 pre-activation RMS at init | 0 | ±0.5 | +0.000 ± 0.007 |
| fc1.weight lr, width | change in fc1 output | 0 | ±0.5 | −0.053 ± 0.010 |
| fc1.weight lr, depth | change in fc1 output | 0 | ±0.5 | +0.182 ± 0.061 (claim run); +0.282 ± 0.088 (alt) |
| patch_embed.weight lr, width | change in patch_embed output | 0 | −0.5 (lr 0) | −0.051 ± 0.015 |
| head.weight lr, width | change in logits | 0 | +0.5 (lr 0) | +0.004 ± 0.005 |
| cls_token lr, width | change in logits; RMS of the update itself | 0 | ±0.5 | logits +0.37 ± 0.14; update +0.225 ± 0.066 |
| ls1.gamma init (constant), depth | RMS of the ls1 branch output at init | −1 | −0.5 | −1.048 ± 0.022 |
| ls1.gamma lr, depth | change in logits from one block's γ step | −1 | 0 | −1.046 ± 0.050 |
| ls2.gamma lr, depth | change in logits | −1 | 0 | −0.957 ± 0.066 (claim run); −1.156 ± 0.081 (alt) |
| ls1.gamma wd, depth | decay-to-update ratio | 0 | −1 (wd 0) | +0.003 ± 0.005 |
| head.weight wd, width | decay-to-update ratio | 0 | −0.5 (wd 0) / +0.5 (wd ∝ n) | −0.028 ± 0.010 |
| patch_embed.weight wd, width | decay-to-update ratio | 0 | +0.5 (wd 0) | +0.050 ± 0.014 |
| cls_token wd, width | decay-to-update ratio on the stream | 0 | +0.5 (wd 0) | −0.246 ± 0.080 |
| head.weight eps, width | eigenvalue of L | +1 | — | step 1: +0.989 ± 0.009; step 10: +1.024 ± 0.010 |
| patch_embed.weight eps_init, width | eigenvalue of L at step 1 | −1 | −0.5 | −1.120 ± 0.078 |
| patch_embed.weight eps_trained, depth | eigenvalue of L | 0 | −1 (init reading) | step 1: −1.06 ± 0.11; step 10: −0.511 ± 0.046; step 40: −0.29 ± 0.13 |
| qkv.weight eps_init, depth | eigenvalue of L at step 1 | −2 | −1 | −2.085 ± 0.090 |
| fc2.weight eps_init, depth | eigenvalue of L at step 1 | −2 | −1 | claim run −0.959 ± 0.081; alt −1.990 ± 0.105 |
| norm2.weight eps_init, depth | √v̂ at step 1 | −1 | −0.5 | claim run −0.524 ± 0.051; alt −1.098 ± 0.063 |
| fc2.bias eps_trained, depth | √v̂ at step 10 | −1 | 0 | −1.096 ± 0.031 |
| ls1.gamma eps_init, width and depth | √v̂ at step 1 | width −1, depth 0 | — | width −1.063 ± 0.061; depth −0.049 ± 0.060 |

Nothing blew up or froze. Final loss was 1.53 → 1.45 across the width sweep and 1.46 → 1.57 across the depth sweep, and logits after training have slope ≈ 0 on both axes.

## Per-cell reasoning

- **fc1 init, depth (falsified).** fc1 reads a LayerNorm output with Θ(1) coordinates, so a std growing like √L makes its pre-activations grow like √L. The claim run shows exactly that, at init and after training. That breaks criterion 1, and once the init is not scaled with depth the slope is flat.
  - Knock-on effect: the claim's fc1 init also makes the fc2-weight and norm2-weight eps quantities scale wrongly. Their claimed exponents (−2 and −1) are right only with the corrected fc1 init.
- **qkv.bias lr, depth (falsified).** One Adam step moves each bias coordinate by Θ(lr). With lr ∝ √L, the q/k/v change grows like √L instead of staying Θ(1). With lr not scaled, the change is flat.
- **norm.weight eps_trained, width (falsified).** After training, the head's weight entries stay about 1/n: the update has rank 4, unit singular vectors and lr ∝ n^(−1/2). So the backward signal reaching this parameter stays about 1/n per coordinate, and so does √v̂. The measurement gives −0.97, not −0.5.
- **fc1.weight lr, depth (inconclusive).** Under lr exponent 0 the in-block change should be flat with depth, and it drifts upward (+0.18 / +0.28). That is not clean enough to support 0, and it doesn't point clearly at another exponent either.
- **cls_token lr and wd, width (inconclusive).** The per-coordinate update grows with width (+0.225 ± 0.066). Ten steps of momentum history add more directions as width grows, which is pre-asymptotic behaviour the task's premise rules out ("a fixed factor that does not grow with width"). That drift shows up in both the logit probe and the decay-to-update ratio, so neither reading cleanly confirms or rejects the claim.
- **patch_embed.weight eps_trained, depth (inconclusive).** The patch tokens get gradient only through the γ-scaled attention of L blocks. At init those L contributions add up incoherently, giving an eigenvalue slope near −1 (the bias's √v̂ slope is about −1/2). As training aligns them the slope moves toward the claimed 0: −1.06, then −0.51, then −0.29 by step 40, but it isn't there yet.
  - Separately, the matching eps_init depth cells, which are not in the shown table, should be −1 for this matrix and −1/2 for `patch_embed.bias`, not 0.

```json
{"cells": [
{"id": "blocks.*.mlp.fc1.weight:init_std:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "fc1 pre-activation RMS +0.504 +- 0.005 (claim) vs +0.006 +- 0.008 (exponent 0)", "confidence": "high", "why": "fc1 reads a LayerNorm output, so std ~ sqrt(L) makes its pre-activations grow like sqrt(L), which breaks stability at init and after training. With no depth scaling the scale is flat, and the claim's growth also corrupts the fc2-weight and norm2-weight eps depth scalings."},
{"id": "blocks.*.attn.qkv.bias:lr:depth", "claimed": "1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "change in qkv output per bias step +0.490 +- 0.011 (claim) vs -0.023 +- 0.016 (exponent 0)", "confidence": "high", "why": "An Adam step moves each bias coordinate by Theta(lr), so lr ~ sqrt(L) makes the q/k/v features change by sqrt(L) and the attention logits blow up. With lr exponent 0 the in-block feature change is Theta(1), as criterion 3 requires."},
{"id": "norm.weight:eps_trained:width", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "sqrt(v_hat) at step 10: -0.968 +- 0.030 (step 1: -1.109 +- 0.066)", "confidence": "high", "why": "After training the head's weight entries stay ~1/n (rank-4 update, unit singular vectors, lr ~ n^-1/2), so the backward signal into the final LayerNorm stays ~1/n per coordinate. The gradient scale and its eps therefore go as n^-1, not n^-1/2."},
{"id": "blocks.*.mlp.fc1.weight:init_std:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "fc1 pre-activation RMS at init +0.000 +- 0.007", "confidence": "high", "why": "Pre-activations stay Theta(1) with std ~ 1/sqrt(fan_in). The alternatives 0 and -1 would give slopes of +0.5 and -0.5."},
{"id": "blocks.*.mlp.fc1.weight:lr:width", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "change in fc1 output -0.053 +- 0.010", "confidence": "high", "why": "Shampoo's update has unit singular values, so a fixed lr gives a Theta(1) feature change for a square-ish hidden matrix. lr exponents of +-1/2 would show slopes of +-0.5."},
{"id": "blocks.*.mlp.fc1.weight:lr:depth", "claimed": "0", "verdict": "INCONCLUSIVE", "supported": "0 (derived)", "measured": "change in fc1 output +0.182 +- 0.061 (claim run), +0.282 +- 0.088 (alt run)", "confidence": "low", "why": "My derivation gives 0 because the gamma factor already carries the 1/L, but the measured in-block change drifts upward with depth. The slope sits between 0 and 0.5 and doesn't separate the claim from an alternative."},
{"id": "patch_embed.weight:lr:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "change in patch_embed output -0.051 +- 0.015", "confidence": "high", "why": "The spectral condition sqrt(fan_out/fan_in) = sqrt(n/48) makes the embedding's update Theta(1) per coordinate. lr exponent 0 would give -0.5."},
{"id": "head.weight:lr:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "change in logits +0.004 +- 0.005", "confidence": "high", "why": "A unit-singular-value update times an aligned input of norm sqrt(n) needs lr ~ n^-1/2 for a Theta(1) logit change. lr exponent 0 would give +0.5."},
{"id": "cls_token:lr:width", "claimed": "1/2", "verdict": "INCONCLUSIVE", "supported": "1/2 (derived)", "measured": "change in logits +0.37 +- 0.14; update RMS +0.225 +- 0.066", "confidence": "low", "why": "For one gradient direction, lr*U = lr*g/|g| has coordinates lr/sqrt(n), so the claim is exactly right in that case. In the run, 10 steps of momentum history add directions that grow with width, which the task's premise excludes, so the measured slope is pre-asymptotic."},
{"id": "blocks.*.ls1.gamma:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "ls1 branch output RMS at init -1.048 +- 0.022", "confidence": "high", "why": "Each branch adds Theta(1/L) to the stream at init, as criterion 3 asks. The 1/sqrt(L) reading would show -0.5."},
{"id": "blocks.*.ls1.gamma:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "change in logits per gamma step -1.046 +- 0.050", "confidence": "high", "why": "Adam moves gamma by ~lr per coordinate and the branch output is Theta(1), so lr ~ 1/L gives a Theta(1/L) stream change per block. lr exponent 0 would give 0."},
{"id": "blocks.*.ls2.gamma:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "change in logits -0.957 +- 0.066 (claim run), -1.156 +- 0.081 (alt run)", "confidence": "medium", "why": "Same mechanism as ls1: the MLP branch's gamma step changes the function by Theta(1/L). The two runs bracket -1."},
{"id": "blocks.*.ls1.gamma:wd:depth", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay-to-update ratio +0.003 +- 0.005", "confidence": "high", "why": "gamma ~ 1/L while the Adam update is ~1 per unit lr, so wd ~ L keeps decay and update balanced. wd exponent 0 would give -1."},
{"id": "head.weight:wd:width", "claimed": "1/2", "verdict": "HOLDS", "supported": "1/2", "measured": "decay-to-update ratio -0.028 +- 0.010", "confidence": "medium", "why": "In the trained regime W h is dominated by the aligned Theta(1) part while lr*U*h is Theta(1) with lr ~ n^-1/2, so wd ~ n^1/2. Reading the criterion off the 1/n random init part instead would give wd ~ n, which predicts +0.5 and is rejected."},
{"id": "patch_embed.weight:wd:width", "claimed": "-1/2", "verdict": "HOLDS", "supported": "-1/2", "measured": "decay-to-update ratio +0.050 +- 0.014", "confidence": "high", "why": "The weight stays Theta(1) per entry while the update's output effect per unit lr is n^-1/2, so wd ~ n^-1/2. wd exponent 0 would give +0.5."},
{"id": "cls_token:wd:width", "claimed": "-1/2", "verdict": "INCONCLUSIVE", "supported": "-1/2 (derived)", "measured": "decay-to-update ratio on the stream -0.246 +- 0.080", "confidence": "low", "why": "The ratio drifts only because the measured update grows with width (+0.225, momentum-history directions the premise excludes). Against wd 0 (+0.5) it still favours the claim, but not cleanly."},
{"id": "head.weight:eps_init:width", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "eigenvalue of L at step 1 +0.989 +- 0.009 (step 10: +1.024 +- 0.010)", "confidence": "high", "why": "G = sum of dz h^T with Theta(1) logit gradients and |h| = sqrt(n), so s^2 ~ n. This holds at init and after training."},
{"id": "patch_embed.weight:eps_init:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "eigenvalue of L at step 1 -1.120 +- 0.078", "confidence": "high", "why": "The stream's backward signal is ~1/n per coordinate over n channels, against fixed 48-dimensional pixel inputs, so s^2 ~ 1/n."},
{"id": "patch_embed.weight:eps_trained:depth", "claimed": "0", "verdict": "INCONCLUSIVE", "supported": "0 trained (trend); -1 at init", "measured": "eigenvalue of L: step 1 -1.06 +- 0.11, step 10 -0.511 +- 0.046, step 40 -0.29 +- 0.13", "confidence": "low", "why": "Patch tokens get gradient only through L gamma-scaled attention paths, which add up incoherently at init (L^-1 for the eigenvalue) and coherently once aligned (L^0). The slope moves toward 0 but hasn't reached it by step 40; the init reading is -1, not 0."},
{"id": "blocks.*.attn.qkv.weight:eps_init:depth", "claimed": "-2", "verdict": "HOLDS", "supported": "-2", "measured": "eigenvalue of L at step 1 -2.085 +- 0.090 (step 10: -2.032 +- 0.072)", "confidence": "high", "why": "The backward signal inside a block carries gamma ~ 1/L and the inputs are Theta(1), so s^2 ~ L^-2."},
{"id": "blocks.*.mlp.fc2.weight:eps_init:depth", "claimed": "-2", "verdict": "HOLDS", "supported": "-2", "measured": "-1.990 +- 0.105 (corrected fc1 init); -0.959 +- 0.081 under the claim's own fc1 init", "confidence": "medium", "why": "With Theta(1) inputs, s^2 ~ L^-2 as derived. Under the claim's whole table, fc2's input grows like sqrt(L), so the claimed -2 only holds after fixing the fc1 init cell."},
{"id": "blocks.*.norm2.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.098 +- 0.063 (corrected fc1 init); -0.524 +- 0.051 under the claim's own fc1 init", "confidence": "medium", "why": "The gradient is fc1^T times an in-block signal of ~1/(nL), so it scales as L^-1 with the correct fc1 init. The claim's sqrt(L) fc1 init turns that into L^-1/2."},
{"id": "blocks.*.mlp.fc2.bias:eps_trained:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(v_hat) at step 10 -1.096 +- 0.031", "confidence": "high", "why": "The bias gradient is the branch's backward signal, gamma * g_stream ~ 1/(nL). Exponent 0 is clearly rejected."},
{"id": "blocks.*.ls1.gamma:eps_init:width", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "sqrt(v_hat) at step 1 -1.063 +- 0.061 (depth: -0.049 +- 0.060, claimed 0)", "confidence": "high", "why": "gamma's gradient is the stream signal (~1/n) times a Theta(1) branch output, with no 1/L factor. Both the width (-1) and depth (0) cells match."}
]}
```

Everything is in `/tmp/claude-0/-home-user/8f762297-1aff-5fdb-9c9f-bea4a9ca0358/scratchpad/`:
- `h.py` is the harness;
- `exp.py` runs the sweeps;
- `an.py` fits the slopes;
- `chk.py` runs the two follow-up checks;
- `w.json`, `d.json` and `d_alt.json` hold the raw results.
