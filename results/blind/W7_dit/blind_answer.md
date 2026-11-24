I derived the full table and checked it numerically. Everything below holds up except one cell that I measured only at small scale (in_proj `eps_trained` along head_dim), and one second-order effect that the theory predicts but my short runs did not show. Both are in the open list.

## (a) Derivation per parameter class

Notation: n = width = H·h. "Aligned" means Adam's ≈ sign-shaped update ΔW acts on an input it is correlated with, so ΔW·x ≈ lr · fan_in · |x|.

**Input-type weights:** `x_embedder.weight` (fan-in 16), `t_embedder.mlp.0.weight` (fan-in 32) and `y_embedder.weight` (one-hot input).
- Their fan-in is fixed, so muP keeps both the init std and the lr at Θ(1): exponent 0 for each. This keeps x₀ and c at Θ(1) coordinates. Note that Xavier's natural n^-1/2 is overridden here.
- Depth: an O(1) change to x₀ or c is already an O(1) change to the function, so the depth exponent is 0.
- The gradient they see is ∂L/∂x or ∂L/∂c, which is about 1/n per coordinate. That gives eps exponent −1 in both regimes.

**Hidden n→n weights:** `t_embedder.mlp.2`, `fc1`, and `in_proj` along the heads axis.
- Init std ∝ n^-1/2 and Adam lr ∝ n^-1, so ΔW·x = lr·n = Θ(1).
- Biases keep lr exponent 0.

**Placing the 1/L depth factor (adaLN-Zero).**
- A block changes the stream by gate ⊙ f. The forward pass has no multiplier, so the 1/L has to come either from the gate (the modulation output) or from f (the branch output layers).
- The gate shares a tensor with shift and scale. If the gate carried the 1/L, shift and scale would also become Θ(1/L), and their effect on the stream would drop to 1/L², which makes them lazy.
- So the 1/L goes into the branch output layers instead:
  - `out_proj` and `fc2`: init std ∝ n^-1/2 · L^-1, lr ∝ n^-1 · L^-1.
  - Their biases: lr ∝ L^-1.
  - Modulation weight: lr ∝ n^-1 · L^0; modulation bias: lr L^0.
- With this, gate, shift and scale all move Θ(1). Each block changes the stream by Θ(1/L). `in_proj`, `fc1` and the modulation still change features inside each block by Θ(1), as criterion 3 requires.

**Attention along the head_dim axis.** The scale is fixed at 1/√h.
- After one step, Δk is aligned with q₀: the k-gradient is a weighted sum of the queries. The logit change is then q₀·Δk/√h ≈ √h · lr · n.
- To keep that O(1), `in_proj_weight` needs lr ∝ n^-1 · h^-1/2. That is exponent **−3/2 along head_dim** and −1 along heads.
- `in_proj_bias` needs lr ∝ h^-1/2: −1/2 along head_dim, 0 along heads.
- The init stays at n^-1/2 so that q, k and v remain Θ(1) at init.
- Cost: q, k and v sit in one fused tensor, so v also learns slowly along head_dim (Δv ∝ h^-1/2). Stability forces this.

**Final layer.**
- `final_layer.linear` is a muP output layer (fan-out fixed): zero init, lr ∝ n^-1.
- `final_layer.adaLN_modulation` is hidden-like (input c): lr ∝ n^-1.
- Neither has a depth factor.

**Epsilon.** eps should scale with the gradient size, which is roughly |√v|.
- The stream gradient ∂L/∂x is about 1/n per coordinate. That gives −1 for:
  - the input-type weights (`x_embedder`, `t_embedder.mlp.0`, `y_embedder`)
  - `t_embedder.mlp.2`
  - `out_proj` and `fc2`
  - `final_layer.adaLN_modulation`
- Gradients for the modulation, `in_proj` and `fc1` pass through the 1/L-scaled branch output layers. That makes them about 1/(nL), so the depth exponent is −1.
- The `final_layer.linear` gradient is δ⊗h = Θ(1), so its exponent is 0.
- Trained regime only:
  - Once the head's output gradient lines up with v, ∂L/∂logit is Θ(1/L) per head.
  - The q and k rows of `in_proj` then have gradients of about h^-1/2 / L, so `eps_trained` is **−1/2 along head_dim**.
  - At init this alignment does not exist yet, so `eps_init` stays −1.

**Weight decay (criterion 5).**
- Required balance: lr·wd·|Px| ≈ |ΔP_grad·x|.
- Random-init weights where the init dominates: wd ∝ fan_in · |x| / |Px|.
  - Hidden weights: wd ∝ n, i.e. lr·wd stays constant.
  - `out_proj` and `fc2`: their output and update are both Θ(1/L), so wd ∝ 1/lr, i.e. ∝ n·L.
  - Fixed-fan-in weights: exponent 0.
- Zero-init tensors (modulation, final layer, all biases): the trained value is the sum of past updates, so wd ∝ 1/lr.
- I measure the effect at the layer the tensor feeds directly: q/k/v for `in_proj`, not the logit.

**Checks run.** Each ran at three sizes per axis, averaged over 2–3 seeds:
1. **Init coordinate scales.** I checked x₀, c, the logits, f and the hidden activations at h ∈ {16, 64, 256}, H ∈ {2, 8, 32} and L ∈ {1, 4, 16, 64}. All are flat in size, and f ∝ L^-1.00 along depth.
2. **One sign-step on each tensor alone, after 40 steps of training.**
   - The change in what each tensor feeds is flat in size, apart from the slow v-learning described above. `out_proj` and `fc2` changes scale as L^-1.
   - Max logit change: +0.05 along head_dim with lr −3/2. A control run with lr −1 gives +0.36, close to the predicted +1/2.
3. **Per-block stream change after training.** It scales as L^-0.95 (L = 4 to 64).
4. **Gradient RMS per parameter, early (steps 3–5) and trained (40 and 200 steps).**
   - Matches the eps exponents above.
   - The q and k rows reach about −0.43 along head_dim by step 200. This is the only `eps_trained` cell that differs from `eps_init`.

## (b) Assumptions
- Standard muP worst-case alignment: an update is correlated with the input it acts on, Δk is aligned with q₀, and the head-output gradient is aligned with v in the trained regime.
- Adam's update is treated as sign-like, with eps smaller than |√v|.
- The depth placement uses the a = 0 member of the family (1/L on the branch output layers, not on the gate).
- Weight decay is measured at the output of the layer the tensor feeds. "Trained magnitude" of zero-init tensors means the sum of updates over a fixed number of steps.
- The gradient flowing backward through Wq₀ᵀ (the attention-logit path) is treated as CLT-sized and not amplified further upstream.

## (c)

```json
{"axes": ["head_dim", "heads", "depth"],
 "knobs": {},
 "params": {
  "x_embedder.weight": {"init_std": {"head_dim": "0", "heads": "0", "depth": "0"}, "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "x_embedder.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "t_embedder.mlp.0.weight": {"init_std": {"head_dim": "0", "heads": "0", "depth": "0"}, "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "t_embedder.mlp.0.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "t_embedder.mlp.2.weight": {"init_std": {"head_dim": "-1/2", "heads": "-1/2", "depth": "0"}, "lr": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "t_embedder.mlp.2.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "y_embedder.weight": {"init_std": {"head_dim": "0", "heads": "0", "depth": "0"}, "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "blocks.*.adaLN_modulation.1.weight": {"init_std": "zero", "lr": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "blocks.*.adaLN_modulation.1.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "blocks.*.attn.mha.in_proj_weight": {"init_std": {"head_dim": "-1/2", "heads": "-1/2", "depth": "0"}, "lr": {"head_dim": "-3/2", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1/2", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "blocks.*.attn.mha.in_proj_bias": {"init_std": "zero", "lr": {"head_dim": "-1/2", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1/2", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "1/2", "heads": "0", "depth": "0"}},
  "blocks.*.attn.mha.out_proj.weight": {"init_std": {"head_dim": "-1/2", "heads": "-1/2", "depth": "-1"}, "lr": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "1", "heads": "1", "depth": "1"}},
  "blocks.*.attn.mha.out_proj.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "-1"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "1"}},
  "blocks.*.mlp.fc1.weight": {"init_std": {"head_dim": "-1/2", "heads": "-1/2", "depth": "0"}, "lr": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "blocks.*.mlp.fc1.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.weight": {"init_std": {"head_dim": "-1/2", "heads": "-1/2", "depth": "-1"}, "lr": {"head_dim": "-1", "heads": "-1", "depth": "-1"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "1", "heads": "1", "depth": "1"}},
  "blocks.*.mlp.fc2.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "-1"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "1"}},
  "final_layer.adaLN_modulation.1.weight": {"init_std": "zero", "lr": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "final_layer.adaLN_modulation.1.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_trained": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}},
  "final_layer.linear.weight": {"init_std": "zero", "lr": {"head_dim": "-1", "heads": "-1", "depth": "0"}, "eps_init": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_trained": {"head_dim": "0", "heads": "0", "depth": "0"}, "wd": {"head_dim": "1", "heads": "1", "depth": "0"}},
  "final_layer.linear.bias": {"init_std": "zero", "lr": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_init": {"head_dim": "0", "heads": "0", "depth": "0"}, "eps_trained": {"head_dim": "0", "heads": "0", "depth": "0"}, "wd": {"head_dim": "0", "heads": "0", "depth": "0"}}
 },
 "open": [
  {"what": "Where the 1/L of each residual block sits: on the gate (via the adaLN modulation lr) or on the branch output layers (out_proj, fc2)", "family": "for a in [0,1]: blocks.*.adaLN_modulation weight/bias lr depth exponent -a, eps depth exponent -1+... shifts accordingly; out_proj.weight and fc2.weight init_std and lr depth exponent -(1-a), their biases lr -(1-a), wd on those +(1-a), adaLN wd +a. Picked a=0 because a>0 makes the shift/scale rows (same tensor as the gate) sub-maximal / lazy (their effect is O(1/L^(1+a)) per block)."},
  {"what": "The k-part of in_proj_bias has exactly zero gradient (softmax is shift-invariant per query row)", "family": "its lr/eps are irrelevant; it only feels weight decay, which keeps it at its zero init. The table's in_proj_bias entries are set by the q and v parts."},
  {"what": "Along head_dim the fixed 1/sqrt(h) attention scale cannot be fully muP-compatible without a knob: the fused in_proj lr has to drop to n^-1 h^-1/2, so v learns sub-maximally (dv ~ h^-1/2)", "family": "no alternative within init/lr/eps/wd; shrinking the in_proj init instead would collapse q/k/v at init (violating criterion 1)"},
  {"what": "Under the strongest worst-case alignment, the trained-regime backward signal through the q/k path (W_q0^T dL/dq ~ n^-1/2) could also dominate updates of tensors upstream of attention along head_dim", "family": "would push eps_trained of upstream tensors toward -1/2 and their lr down by up to h^-1/2 along head_dim; not seen numerically up to h=256 in 40-200 steps (x_embedder, modulation gradients stayed at about n^-1), so not applied"}
 ],
 "assumptions": [
  "muP worst-case alignment: an Adam update is sign-like and correlated with the input it acts on; dk aligns with q0 and dq with k0; in the trained regime the head-output gradient aligns with v",
  "eps is small compared with |sqrt(v)| and scales with the per-entry gradient RMS of the tensor; for in_proj, the asymptotically dominant rows (q/k in the trained regime) set the scale",
  "depth: CompleteP-style 1/L per block, realized through out_proj/fc2 init and lr scaled by 1/L (no multiplier in the forward pass); in-block weights keep lr L^0",
  "weight decay is measured at the output of the layer the tensor feeds; for zero-init tensors the trained magnitude is the sum of updates over the fixed step count, so wd scales as 1/lr; for random-init tensors whose init dominates, wd scales as fan_in*|x|/|Px|",
  "batch size, steps, tokens, classes and input size fixed; betas fixed; no knobs exist",
  "numerical checks: init scales, one-step-per-tensor effects and gradient RMS at head_dim 16/64/256, heads 2/8/32, depth 1/4/16/64 (3 seeds, 40 steps; 200 steps for the q/k row gradients) agree with the table; the head_dim lr control (in_proj lr -1) shows the one-step logit change growing as h^0.36, compared with h^0.05 for -3/2"
 ]}
```
