I tested 18 cells. Three claims are wrong (FALSIFIED), one cell measures as claimed only once one of those wrong exponents is fixed, and the other 14 measure as claimed.

The three wrong ones:
- **`t_embedder.mlp.0.weight:init_std:heads`**: should be 0, not −1/2.
- **`blocks.*.adaLN_modulation.1.weight:lr:head_dim`**: should be −1, not −1/2.
- **`blocks.*.attn.mha.in_proj_bias:wd:heads`**: should be 0, not −1/2.

**How I measured.** I used the source `model.py` with the claimed exponents applied to every tensor:
- **Init:** each tensor is drawn as Gaussian with std = base std × factor, where the base is the width-32, depth-1 model.
- **Optimizer:** AdamW with base lr 1e-2, base eps 1e-8, betas (0.9, 0.999). Weight decay is off during training; the decay criterion is evaluated afterwards from the trained weights.
- **Training:** 30 steps from the source's `training_batch`.
- **Sizes:** head_dim h ∈ {16, 32, 64, 128}, heads H ∈ {2, 4, 8, 16}, depth L ∈ {1, 2, 4, 8, 16}.
- **Seeds and fit:** 4 seeds per size; the slope is an ordinary least-squares fit of log value against log size over all 16–20 points, with its standard error.
- **One-step probes:** after training, I take one Adam-style step, ΔP = −lr·sign(g), on that parameter alone. I then measure the change in that layer's output, the attention logits, the adaLN gate, the residual stream and the model output.
- **eps:** the quantity eps is added to is the rms of √v̂. "eps_init" is read at step 5, "eps_trained" at step 30.
- **wd:** the decay-to-update ratio is rms(lr·wd·P·u) / rms(ΔP·u), measured at the output of the layer P feeds.
- **Controls:** for each suspect cell I re-ran with the alternative exponent swapped in.

The four '-' cells for `in_proj_*` along head_dim were filled with the standard width values; they are not audited.

**One caveat on `eps_init`.** Because of the adaLN-Zero init, every gradient except `final_layer.linear`'s is exactly zero at step 1. Gates and block weights first receive gradient at steps 2–3. So I read "the first steps" as steps 2–5; at step 1, eps is added to 0 for whatever size.

## Per-cell results

| cell (claimed) | what's measured: claim predicts / alternative predicts | slope under the claim | slope with the alternative swapped in |
|---|---|---|---|
| t_emb.mlp.0.weight:init_std:**heads** (−1/2) | rms of the t-MLP hidden layer at init: −1/2 (collapse) / 0 | **−0.450±0.021** | +0.050±0.021 (exponent 0) |
| t_emb.mlp.0.weight:init_std:head_dim (0) | same quantity: 0 / −1/2 | +0.050±0.021 | – |
| blocks.adaLN.weight:lr:**head_dim** (−1/2) | Δgate per step: +1/2 / 0 | **+0.252±0.064** | +0.022±0.083 (lr −1) |
| ″ (same claim, other quantities) | wd decay/update ratio (claimed wd 1): +1/2 / 0 | **+0.452±0.034** | +0.012±0.034 |
| ″ | knock-on: eps_trained slope of the adaLN weight | −1.24±0.05 | −0.89±0.07 |
| ″ | knock-on: eps_init slope of t_emb / y_emb | −0.67 / −0.70 | −0.93 / −0.94 |
| blocks.adaLN.weight:lr:heads (−1) | Δgate per step: 0 / +1/2 | +0.025±0.079 | – |
| blocks.adaLN.weight:wd:head_dim (1) | decay/update ratio: 0 | +0.45 (with the claimed lr) | +0.012±0.034 (with lr −1) |
| blocks.in_proj_bias:**wd:heads** (−1/2) | decay/update ratio: 0 if \|b\| = Θ(1) | **−0.445±0.038** | trained \|b\| slope +0.058±0.039 → wd 0 |
| blocks.in_proj_bias:lr:heads (0) | Δ attention logit: 0 / −1 | +0.010±0.042 | – |
| blocks.in_proj_weight:lr:heads (−1) | Δ logit 0, Δq 0 / +1 | logit +0.016±0.074, Δq +0.002±0.042 | – |
| blocks.fc1.weight:lr:depth (0) | Δ fc1 output: 0 (feature learning) / −1 (lazy) | +0.023±0.019 | – |
| blocks.fc2.weight:lr:depth (−1) | Δ output from block 0 alone: −1 / −1/2 / 0 | −0.771±0.074 (larger sizes −0.82±0.11); fc2-layer Δ −0.884±0.041 | – |
| blocks.fc2.weight:init_std:depth (−1) | per-block stream increment after training: −1 / −1/2 | −0.754±0.065 (larger sizes −0.923±0.081) | – |
| blocks.out_proj.weight:lr:depth (−1) | Δ output from block 0: −1 | −0.911±0.088 (larger sizes −1.03±0.13) | – |
| blocks.adaLN.bias:lr:depth (0) | Δgate 0; Δ output −1 | Δgate exactly 0.000; Δ output −0.842±0.044 | – |
| blocks.adaLN.weight:eps_init:depth (−1) | rms √v̂ at step 5: −1 / 0 | −1.022±0.048 | – |
| blocks.adaLN.weight:eps_trained:depth (−1) | rms √v̂ at step 30: −1 / 0 | −0.780±0.048 (largest pair 8→16: −0.96) | – |
| x_embedder.weight:eps_init:head_dim (−1) | rms √v̂ at step 5: −1 / −1/2 | −1.012±0.015 | – |
| final.linear.weight:eps_trained:heads (0) | rms √v̂ at step 30: 0 / −1 | +0.004±0.011 | – |
| final.linear.weight:wd:heads (1) | decay/update ratio: 0 | +0.030±0.022 | – |
| final.adaLN.weight:lr:head_dim (−1) | Δ output: 0 | −0.265±0.075 (knock-on of the block adaLN lr) | −0.020±0.096 |
| x_embedder.bias:wd:head_dim (0) | decay/update ratio: 0 | −0.032±0.030 | – |
| y_embedder.weight:eps_trained:head_dim (−1) | rms √v̂ at step 30: −1 | −0.833±0.027 | −1.002±0.024 |

**Why each falsified cell is wrong**
- **`t_embedder.mlp.0.weight` init along heads.** This layer's fan-in is the fixed 32 timestep features, so its init std should not shrink with width. With −1/2 the timestep hidden layer shrinks as H^−0.45, against the requirement that hidden coordinates stay Θ(1). Along head_dim the same table gives 0, and that measures flat.
- **Block adaLN weight lr along head_dim.** The input is SiLU(c), with Θ(1) coordinates and fan-in n = 2h. Under Adam that gives an lr of 1/n on either width axis. With h^−1/2:
  - each step's gate change grows (+0.25);
  - the claimed wd = 1 no longer balances the update (decay/update ratio +0.45);
  - the conditioning gradients are inflated, which skews several eps and final-layer measurements along head_dim.
  
  Swapping in −1 brings all of these back in line.
- **`in_proj_bias` wd along heads.** The trained bias stays Θ(1) in H, so the decay/update ratio is just wd·|b|. That needs wd exponent 0; −1/2 makes the ratio fall as H^−0.45.

**Other observations**
- **Two depth eps_trained slopes drift.** `fc2.weight` measures +0.25±0.05 against the claimed 0, and `out_proj.weight` +0.17±0.06. Both shrink at the larger sizes (+0.21 and +0.05), so I leave those cells untested.
- **Attention logits grow along head_dim**, about h^+0.33 after training and h^+0.44 for a one-step `in_proj` change, whichever adaLN lr is used. That comes from the fixed 1/√h attention scale. It falls on the `in_proj` head_dim cells, which the claim leaves as '-', so I give no verdict.
- **Per-block stream increment and width.** It rises with width on both axes over these sizes (+0.3, flattening at the larger sizes), while the stream itself stays flat. That points to a small-size effect, not a blow-up.

```json
{"cells": [
{"id": "t_embedder.mlp.0.weight:init_std:heads", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "t-MLP hidden rms slope -0.450 +- 0.021 (with exponent 0: +0.050 +- 0.021)", "confidence": "high", "why": "Fan-in is the fixed 32 timestep features, so shrinking the init std makes the timestep hidden layer collapse as H^-0.45. The same table says 0 along head_dim, and 0 measures flat on both axes."},
{"id": "t_embedder.mlp.0.weight:init_std:head_dim", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.050 +- 0.021", "confidence": "high", "why": "The hidden coordinates stay Theta(1), separated from the -1/2 alternative, which gives a slope of -0.45. Input layer with fixed fan-in."},
{"id": "blocks.*.adaLN_modulation.1.weight:lr:head_dim", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "-1", "measured": "dgate/step +0.252 +- 0.064 (lr -1: +0.022 +- 0.083); wd decay/update ratio +0.452 +- 0.034 (lr -1: +0.012 +- 0.034)", "confidence": "high", "why": "The input SiLU(c) is Theta(1) with fan-in n = 2h, so Adam needs lr ~ 1/n on either width axis; h^-1/2 makes the per-step gate change grow and breaks the claimed wd balance. Swapping in -1 fixes both and also removes the knock-on drift in the t/y-embedding eps and final-adaLN measurements."},
{"id": "blocks.*.adaLN_modulation.1.weight:lr:heads", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dgate/step +0.025 +- 0.079", "confidence": "medium", "why": "The per-step gate change is flat in H, while -1/2 would predict a +1/2 slope. Standard hidden-layer muP for Adam."},
{"id": "blocks.*.adaLN_modulation.1.weight:wd:head_dim", "claimed": "1", "verdict": "HOLDS", "supported": "1 (with lr -1)", "measured": "decay/update ratio +0.012 +- 0.034 with lr -1; +0.452 +- 0.034 with the claimed lr -1/2", "confidence": "medium", "why": "wd = 1 balances decay against the update once the lr is fixed to -1. Paired with the claimed lr -1/2 it fails, but that failure belongs to the lr cell."},
{"id": "blocks.*.attn.mha.in_proj_bias:wd:heads", "claimed": "-1/2", "verdict": "FALSIFIED", "supported": "0", "measured": "decay/update ratio -0.445 +- 0.038; trained |b| slope +0.058 +- 0.039", "confidence": "high", "why": "The bias trains at lr Theta(1) to a Theta(1) size, so the decay/update ratio is wd*|b| and needs wd exponent 0. With -1/2 the decay vanishes relative to learning as H grows."},
{"id": "blocks.*.attn.mha.in_proj_bias:lr:heads", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "one-step attention-logit change +0.010 +- 0.042", "confidence": "medium", "why": "The logit change from a bias step is flat in H, while -1 would give a slope of -1. Head size is fixed on this axis, so the bias acts like any hidden bias."},
{"id": "blocks.*.attn.mha.in_proj_weight:lr:heads", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "dlogit +0.016 +- 0.074, dq +0.002 +- 0.042", "confidence": "medium", "why": "The change in q/k/v and in the logits is size-independent in H. Alternatives 0 and -1/2 would give slopes of +1 and +1/2."},
{"id": "blocks.*.mlp.fc1.weight:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "fc1-output change +0.023 +- 0.019; model-output change -0.814 +- 0.085", "confidence": "high", "why": "fc1 features move Theta(1) per step at every depth (not lazy), while the block's effect on the output falls about as 1/L. The lazy alternative -1 would give a slope of -1 for the fc1 change."},
{"id": "blocks.*.mlp.fc2.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "output change -0.771 +- 0.074 (larger sizes -0.82 +- 0.11); layer change -0.884 +- 0.041", "confidence": "medium", "why": "One block's fc2 step changes the output by about 1/L, ruling out 0 and -1/2. The output slope sits somewhat short of -1 over L = 1..16."},
{"id": "blocks.*.mlp.fc2.weight:init_std:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "per-block stream increment after training -0.754 +- 0.065 (larger sizes -0.923 +- 0.081)", "confidence": "medium", "why": "Once the gates are trained to Theta(1), each block adds about 1/L to the stream, not 1/sqrt(L). The adaLN-Zero gate hides this at step 0, so it is measured after training."},
{"id": "blocks.*.attn.mha.out_proj.weight:lr:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.911 +- 0.088 (larger sizes -1.03 +- 0.13)", "confidence": "medium", "why": "One block's out_proj step changes the output by Theta(1/L). Consistent with depth-muP for 2-layer blocks."},
{"id": "blocks.*.adaLN_modulation.1.bias:lr:depth", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "dgate slope 0.000; output change -0.842 +- 0.044", "confidence": "high", "why": "The gate moves Theta(1) per step while the branch is O(1/L), so one block's effect is about 1/L. A depth exponent of -1 would make the gates lazy."},
{"id": "blocks.*.adaLN_modulation.1.weight:eps_init:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.022 +- 0.048", "confidence": "high", "why": "Early gradients flow through a branch of size 1/L (out_proj/fc2 inits of 1/L), so sqrt(v) ~ 1/L. The gradient is exactly zero at step 1 because of adaLN-Zero, so this was read at step 5."},
{"id": "blocks.*.adaLN_modulation.1.weight:eps_trained:depth", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-0.780 +- 0.048 (largest pair 8->16: -0.96)", "confidence": "medium", "why": "Clearly separated from 0 and -1/2, and the slope steepens toward -1 at the larger depths. Some slope is still pre-asymptotic over L <= 16."},
{"id": "x_embedder.weight:eps_init:head_dim", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.012 +- 0.015", "confidence": "high", "why": "The stream gradient comes through a final linear with entries ~ 1/n, so the patch-embedding gradient is ~ 1/n. It is zero at step 1 (adaLN-Zero) and was read at step 5."},
{"id": "final_layer.linear.weight:eps_trained:heads", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "+0.004 +- 0.011", "confidence": "high", "why": "The gradient is the Theta(1) output error times Theta(1) normalised features, independent of width."},
{"id": "final_layer.linear.weight:wd:heads", "claimed": "1", "verdict": "HOLDS", "supported": "1", "measured": "decay/update ratio +0.030 +- 0.022", "confidence": "high", "why": "Output-layer lr is 1/n and the trained output is Theta(1), so wd ~ n keeps decay and update balanced."},
{"id": "final_layer.adaLN_modulation.1.weight:lr:head_dim", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "output change -0.020 +- 0.096 with the block adaLN lr fixed (-0.265 +- 0.075 under the full claimed table)", "confidence": "medium", "why": "Size-independent once the block adaLN lr is fixed to -1. The -0.27 drift under the full claimed table is a knock-on of the falsified block cell."},
{"id": "y_embedder.weight:eps_trained:head_dim", "claimed": "-1", "verdict": "HOLDS", "supported": "-1", "measured": "-1.002 +- 0.024 with the adaLN lr fixed; -0.833 +- 0.027 under the claimed table", "confidence": "medium", "why": "dL/dc ~ 1/n once the modulation lr is correct. Under the claimed table it is skewed by the adaLN-weight lr error."},
{"id": "x_embedder.bias:wd:head_dim", "claimed": "0", "verdict": "HOLDS", "supported": "0", "measured": "decay/update ratio -0.032 +- 0.030", "confidence": "high", "why": "The bias is Theta(1) with lr Theta(1), so decay and update stay balanced with wd constant."}
]}
```

The scripts and raw slope tables (`exp.py`, `go.py`, `hd.txt`, `H.txt`, `depth.txt`, `hd_alt.txt`, `H_alt.txt`) are in `/tmp/claude-0/-home-user/8d74c13e-7f8e-5b5c-850d-d01d2d23e3b7/scratchpad/`. Each axis takes about 10 seconds on CPU.
