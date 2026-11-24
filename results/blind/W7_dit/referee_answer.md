# Referee report: attention parameters along `head_dim` (linked group 1)

**Verdict: A on all 14 cells.** The group is one disagreement, and B's side is internally consistent but lazy: its fused q/k/v projection stops learning features as `head_dim` grows. Measurements support A on the init/lr/wd cells directly; the eps cells follow from that verdict and A's values match the measured gradient scales.

## Derivation

Along `head_dim`, n = 2h and the score scale 1/√h is fixed, so write everything in powers of h.

**Query/key rows.** One Adam step moves a q coordinate by about lr·n (update aligned with Θ(1) inputs). Call that move δ and the q, k coordinate scale s. Stability of the logits after alignment needs:
- linear term: h·δ·s/√h = O(1);
- bilinear term: h·δ²/√h = O(1), so δ ≤ h^(-1/4).

Maximal update takes δ = h^(-1/4), which forces s ≤ h^(-1/4), and feature learning (δ/s = Θ(1)) forces s = h^(-1/4). Hence in_proj std = n^(-1/2)·h^(-1/4) = **h^(-3/4)**, lr = δ/n = **h^(-5/4)**, bias lr = δ = **h^(-1/4)**.

**Value rows and out_proj.** The tensor is fused, so the value rows share that std and lr: v ~ h^(-1/4), Δv ~ h^(-1/4). For the attention output to be Θ(1) at init, out_proj std·√n·h^(-1/4) = 1, so std = **h^(-1/4)**. For its update, lr·n·h^(-1/4) = 1, so lr = **h^(-3/4)**. This is exactly the standard (-1/2, -1) pair transported by the symmetry v → αv, W_o → W_o/α with α = h^(-1/4).

**Epsilon.** The gradient of an in_proj value-row entry is (1/n)·√n·h^(-1/4) = h^(-3/4), at init and trained. Query/key rows are smaller, so the tensor's scale is **-3/4** for weight and bias. The out_proj gradient is (1/n)·v = **h^(-5/4)**.

**Weight decay.** Decay matches the update when lr·wd = Θ(1) (layer output and per-step change have the same scale), giving **5/4, 1/4, 3/4**.

**What B does instead.** B keeps q, k, v at Θ(1) with standard init and cuts the in_proj lr to h^(-3/2). Logits still move Θ(1) per step, so it is stable. But Δq/q and Δv/v are h^(-1/2), the bilinear term vanishes, and the value path's contribution to the block output vanishes. That violates criteria 2 and 3 ("no block becomes linearised"). It is not a symmetry image of A: init logits are Θ(1) under B and h^(-1/2) under A.

## Measurement

Setup: source model, depth 1, heads 2, h = 16…512 (n = 32…1024), 6 seeds, AdamW with base lr 5e-3, eps 1e-15, wd 0, 60 steps of fresh batches of 2. Base stds are the source's at width 32; non-attention exponents come from the context table. Each step's update was applied to one tensor alone on the same batch. "Early" is steps 3–6 (attention gradients are exactly zero at steps 1–2 because the gates start at zero); "trained" is steps 41–60. Slopes are OLS in log2 h over all seeds ± standard error.

Predictions were fixed before looking. Under each side's own scheme both predict Θ(1) logit change per step, so that cannot separate them; the separating quantities are the feature-learning ratios, where B's scheme should show -1/2 and A's 0.

| Quantity | Prediction (A scheme / B scheme) | A scheme | B scheme |
|---|---|---|---|
| q coordinate at init | -1/4 / 0 | -0.253 ± 0.003 | -0.003 ± 0.003 |
| logit std at init | -1/2 / 0 | -0.514 ± 0.007 | -0.014 ± 0.007 |
| attention output at init | 0 / 0 | -0.007 ± 0.014 | 0.000 ± 0.014 |
| Δq/q per in_proj step, trained | 0 / -1/2 | -0.009 ± 0.022 | -0.370 ± 0.027 (early -0.475 ± 0.009) |
| Δv/v per in_proj step, trained | 0 / -1/2 | -0.036 ± 0.030 | -0.410 ± 0.028 |
| value-path Δout/out, trained | 0 / -1/2 | +0.027 ± 0.035 | -0.352 ± 0.033 (early -0.452 ± 0.011) |
| logit std, trained | ≤ 0 / 0 | -0.178 ± 0.021 | +0.199 ± 0.021 (last three sizes +0.31 ± 0.06) |
| Δlogit per unit in_proj lr, trained | +5/4 / +3/2 | +1.207 ± 0.027 | +1.671 ± 0.036 |
| Δlogit per unit bias lr, trained | +1/4 / +1/2 | +0.151 ± 0.033 (last three +0.21 ± 0.10) | +0.521 ± 0.034 |
| Δout per unit out_proj lr | +3/4 / +1 | +0.829 ± 0.037 (early +0.769 ± 0.014) | +1.208 ± 0.039 (early +0.990 ± 0.014) |
| grad RMS, in_proj_weight, early | -3/4 / -1 | -0.712 ± 0.031 | -0.951 ± 0.029 |
| grad RMS, in_proj_weight, trained | -3/4 / -1/2 | -0.688 ± 0.025 | -0.688 ± 0.031 |
| grad RMS, in_proj_bias, early | -3/4 / -1 | -0.712 ± 0.031 | -0.959 ± 0.030 |
| grad RMS, in_proj_bias, trained | -3/4 / -1/2 | -0.726 ± 0.024 | -0.898 ± 0.027 |
| grad RMS, out_proj.weight, early | -5/4 / -1 | -1.199 ± 0.030 | -0.971 ± 0.029 |
| grad RMS, out_proj.weight, trained | -5/4 / -1 | -1.143 ± 0.029 (last three -1.22 ± 0.10) | -0.730 ± 0.036 |
| wd: (Δq/lr)/q, in_proj_weight | 5/4 / 1 | ≈ +1.24 | ≈ +1.13 |
| wd: (Δq/lr)/‖b‖, in_proj_bias | 1/4 / 1/2 | ≈ +0.26 | ≈ +0.56 |
| wd: (Δout/lr)/out, out_proj | 3/4 / 1 | ≈ +0.77 | ≈ +1.06 |

The three wd rows are sums of two fitted slopes, so they carry roughly ±0.03–0.04.

What the numbers say:

- **A's scheme behaves as derived.** Features move Θ(1) relatively (slopes ≈ 0), the value path contributes Θ(1), logits stay bounded, and the implied lr exponents are -1.21 (in_proj), -0.83/-0.77 (out_proj) and about -0.15 to -0.24 (bias). The bias logit slope is pre-asymptotic and the weakest of these.
- **B's scheme goes lazy.** Per-step relative change of q, v and the value-path output fall at -0.35 to -0.48, as predicted for a non-maximal parametrisation. A's larger effective step is stable, so B is not "as fast as stability allows".
- **B's trained cells are not reproduced even under B's own scheme.** Its logits and per-step logit change drift upward (+0.17 to +0.31), its trained in_proj_bias gradient is -0.90 against its claimed -1/2, and its trained out_proj gradient is -0.73 against -1.
- **Init alone is inconclusive.** Both inits give a Θ(1) attention output; the init cells are decided by the trained-regime ratios.
- **Caveat on eps.** Under A's scheme the query/key rows' gradients scale as -1.15 early and -1.09 trained, below the value rows' -0.70. A per-tensor eps at -3/4 tracks the dominant value rows; a reading keyed to the q/k rows would match neither claim. I predicted the trained q/k rows would reach -3/4 and they did not within 60 steps.
- **Hybrid check (B's init with A's lr).** Logits grow at +0.30 (last three sizes +0.51) against a predicted +1/4. This only weakly separates from B's own drift, so I count it as inconclusive.
- **B's declaration is right.** The key part of `in_proj_bias` has zero gradient (max 4e-10 against 8e-4 on the query rows); it is not what the dispute turns on.

One reading could favour B: criterion 1's "hidden coordinates stay Θ(1) at init" taken to include q/k/v, which shrink as h^(-1/4) under A. I do not think it holds: q/k/v are internal to the attention layer, its output coordinates are Θ(1), and criteria 2–3 explicitly rule out the lazy alternative.

```json
{"cells": [
{"id": "blocks.*.attn.mha.in_proj_weight:init_std:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "high", "measured": "init alone inconclusive (attention output slope ~0 under both); trained dq/q per step: A scheme -0.009 +- 0.022, B scheme -0.370 +- 0.027", "why": "With the 1/sqrt(h) score scale fixed, maximal stable q/k updates are h^-1/4 per coordinate, so q/k must sit at h^-1/4, i.e. std n^-1/2 h^-1/4. B's Theta(1) q/k with a reduced lr is stable but its relative feature change vanishes (lazy)."},
{"id": "blocks.*.attn.mha.in_proj_weight:lr:head_dim", "verdict": "A", "correct": "-5/4", "confidence": "high", "measured": "dlogit per unit lr, A scheme trained: +1.207 +- 0.027 (last three sizes +1.248 +- 0.070); B scheme: +1.671 +- 0.036", "why": "The bilinear term h*dq*dk/sqrt(h) caps dq at h^-1/4 = lr*n, giving lr h^-5/4, and A's scheme measured stable with Theta(1) relative updates. B's h^-3/2 leaves dq/q and the value path shrinking at about -0.35 to -0.48."},
{"id": "blocks.*.attn.mha.in_proj_weight:eps_init:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad RMS steps 3-6, A scheme: -0.712 +- 0.031 (B scheme: -0.951 +- 0.029)", "why": "Under the correct (A) init the tensor's gradient is dominated by the value rows at h^-3/4. B's -1 holds only under B's own rejected parametrisation; q/k rows alone scale near -1.15, matching neither."},
{"id": "blocks.*.attn.mha.in_proj_weight:eps_trained:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad RMS steps 41-60, A scheme: -0.688 +- 0.025 (B scheme: -0.688 +- 0.031, not B's -1/2)", "why": "Trained gradient scale stays h^-3/4 under A's scheme, value-row dominated. B's -1/2 is not reproduced even under B's own scheme."},
{"id": "blocks.*.attn.mha.in_proj_weight:wd:head_dim", "verdict": "A", "correct": "5/4", "confidence": "high", "measured": "(dq per unit lr)/q, A scheme trained: about +1.24 (B scheme: about +1.13)", "why": "Decay and update both act on q at scale h^-1/4, so lr*wd = Theta(1) and wd = 1/lr = h^5/4. B's 1 is consistent only with its lazy lr."},
{"id": "blocks.*.attn.mha.in_proj_bias:lr:head_dim", "verdict": "A", "correct": "-1/4", "confidence": "high", "measured": "dlogit per unit lr, A scheme trained: +0.151 +- 0.033 (last three +0.214 +- 0.104, pre-asymptotic toward 1/4); (dq/lr)/q about +0.24; B scheme: +0.521 +- 0.034", "why": "A bias step moves q by lr and must match the h^-1/4 scale of q, so lr is h^-1/4. B's -1/2 matches its Theta(1)-q lazy scheme; the zero-gradient key part is correctly declared but irrelevant."},
{"id": "blocks.*.attn.mha.in_proj_bias:eps_init:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad RMS steps 3-6, A scheme: -0.712 +- 0.031 (B scheme: -0.959 +- 0.030)", "why": "dL/dv is (1/n)*sqrt(n)*h^-1/4 = h^-3/4 and dominates the bias gradient under the correct init. B's -1 belongs to its own parametrisation."},
{"id": "blocks.*.attn.mha.in_proj_bias:eps_trained:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "medium", "measured": "grad RMS steps 41-60, A scheme: -0.726 +- 0.024 (B scheme: -0.898 +- 0.027, not B's -1/2)", "why": "Trained bias gradient stays h^-3/4 under A's scheme. B's -1/2 is contradicted even under its own scheme, where value rows dominate at about -0.9."},
{"id": "blocks.*.attn.mha.in_proj_bias:wd:head_dim", "verdict": "A", "correct": "1/4", "confidence": "high", "measured": "(dq per unit lr)/|b|, A scheme trained: about +0.26 (B scheme: about +0.56)", "why": "The bias is the accumulated sum of lr-sized steps, so decay matches the update when lr*wd = Theta(1), giving wd = h^1/4 with A's lr. The cell is slaved to the lr cell."},
{"id": "blocks.*.attn.mha.out_proj.weight:init_std:head_dim", "verdict": "A", "correct": "-1/4", "confidence": "high", "measured": "attention output at init, A scheme: -0.007 +- 0.014 with v at -0.25; B scheme: 0.000 +- 0.014 (init alone inconclusive, decided by the linked in_proj cells)", "why": "The fused projection puts v at h^-1/4, so out_proj needs std h^-1/4 for a Theta(1) branch output: the standard init transported by the exact v/out_proj rescaling symmetry. B's -1/2 is right only with Theta(1) v, i.e. with its lazy in_proj."},
{"id": "blocks.*.attn.mha.out_proj.weight:lr:head_dim", "verdict": "A", "correct": "-3/4", "confidence": "high", "measured": "dout per unit lr, A scheme: +0.769 +- 0.014 early, +0.829 +- 0.037 trained; B scheme: +0.990 +- 0.014 early, +1.208 +- 0.039 trained", "why": "One step changes the output by lr*n*|v| = lr*h^3/4 when v is h^-1/4, so lr is h^-3/4. The measured per-unit-lr slope under A's scheme is 0.77 to 0.83."},
{"id": "blocks.*.attn.mha.out_proj.weight:eps_init:head_dim", "verdict": "A", "correct": "-5/4", "confidence": "medium", "measured": "grad RMS steps 3-6, A scheme: -1.199 +- 0.030 (B scheme: -0.971 +- 0.029)", "why": "The gradient is dL/dout (1/n) times v (h^-1/4) = h^-5/4, and the measurement is within two standard errors of that. B's -1 assumes Theta(1) v."},
{"id": "blocks.*.attn.mha.out_proj.weight:eps_trained:head_dim", "verdict": "A", "correct": "-5/4", "confidence": "medium", "measured": "grad RMS steps 41-60, A scheme: -1.143 +- 0.029 (last three sizes -1.224 +- 0.102); B scheme: -0.730 +- 0.036", "why": "Same h^-5/4 scale persists after training under A's scheme; the fit is mildly pre-asymptotic but closer to -5/4 than -1. B's -1 is not reproduced under its own scheme."},
{"id": "blocks.*.attn.mha.out_proj.weight:wd:head_dim", "verdict": "A", "correct": "3/4", "confidence": "high", "measured": "(dout per unit lr)/out, A scheme: about +0.77 (B scheme: about +1.06)", "why": "Decay and update both act on a Theta(1) branch output, so lr*wd = Theta(1) and wd = h^3/4 with A's lr. B's 1 follows from its own lr and falls with it."}
]}
```

Scripts and raw results are in `/tmp/claude-0/-home-user/7adbadc2-87d4-5866-b1fc-504de33d3522/scratchpad/ref` (`exp.py`, `fit.py`, `res_A.json`, `res_B.json`, `res_BA.json`).
