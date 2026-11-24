I've derived the full table and checked it numerically. All the checks at initialisation match it along both axes. The checks of the trained regime were partly inconclusive (details under Checks).

The one thing to know before using it: with the attention scale fixed at 1/√head_dim, and q, k and v sharing one matrix and one init std, no allowed choice of coefficients is stable against every alignment. The table counts the q·k alignment caused by the q/k parameters' own updates. Changes to the residual stream that reach the queries through the random initial weights are not covered; this is the first item under `open`.

## (a) Derivation per parameter class

**Muon geometry.** The update U has singular values of order one, and it acts on the layer's input h with those full singular values. So a step changes the layer's output by about lr·‖h‖ ≈ lr·√fan_in. Keeping each output coordinate's change at Θ(1) gives lr ∝ √(fan_out/fan_in). The size of the gradient does not affect the step, so eps only has to follow ‖M‖_F.

**Embeddings** (`patch_embed.weight` n×48, `cls_token` n×1, `pos_embed` 5×n). The fixed side is the input, so U's entries are about n^-1/2. Therefore lr ∝ n^1/2 and init std is n^0, which keeps the stream coordinates Θ(1).
- Gradient size: ‖G‖ ~ n^-1/2, because the stream gradient has coordinates of order 1/n.
- `patch_embed` only feeds the 4 patch tokens, which reach the class-token output only through attention. At init the L blocks add those contributions with random signs, so the gradient falls like L^-1/2 (eps_init depth −1/2). Once training aligns them it is depth-independent (eps_trained 0).
- Weight decay: one decay step changes the stream by lr·wd·Θ(1), while one update step changes it by lr·n^-1/2. Matching them gives wd ∝ n^-1/2.

**Hidden matrices** (`proj`, `fc1`, `fc2`).
- Init std ∝ n^-1/2; lr has width exponent 0.
- Depth: per CompleteP-style depth scaling, the 1/L sits in the LayerScale vectors, so these matrices keep lr ∝ L^0 and their features learn at Θ(1) inside each block.
- Gradient: it passes through γ ~ 1/L, so ‖G‖ ~ L^-1 and eps ∝ L^-1.
- Weight decay: the decay step changes the output by ‖Wh‖ ~ √n and the update by ‖Uh‖ ~ √n, so wd has width exponent 0.

**qkv (fused).**
- Init std n^-1/2 keeps q, k and v at Θ(1), and the initial attention logits at σ²n = Θ(1).
- Muon's first step already makes Δq line up with k, because the gradient for q is a sum of keys. The logit change is then about n·lr/√(n/2) ∝ lr·√n. So lr ∝ n^-1/2, and the v rows inherit this smaller rate (the cost of fusing).
- Gradient at init: q, k and v gradients all have norm about n^-1/2·L^-1, so ‖G‖ ~ L^-1.
- Gradient once trained: the attention-probability gradient ~ 1/L once aligned, so the q gradient grows to norm 1/L and ‖G‖ ~ n^1/2·L^-1. This is why eps_trained = (+1/2, −1).
- Weight decay: measured on the qkv outputs, wd ~ n^0.

**qkv.bias.**
- The q part directly shifts the queries along the keys, so lr ∝ n^-1/2.
- Weight decay: a zero-initialised parameter grows to about T·lr, so wd ∝ 1/lr, which gives n^+1/2.
- The gradient of the k part is exactly zero (softmax is shift-invariant), so it never moves.
- eps: −1 at init; −1/2 once trained, following the q part.

**LayerScale γ.**
- Init value ∝ L^-1, so each block changes the stream by Θ(1/L).
- With AdamW the step is Δγ ⊙ f with f = Θ(1), so lr ∝ L^-1 (width exponent 0).
- Gradient: g = Σ f·dx ~ n^-1·L^0, so eps width −1, depth 0.
- Weight decay: γ ~ 1/L, so wd ∝ L, and lr·wd stays constant.

**LayerNorm gains and biases, other biases** (AdamW).
- Each entry's step is about lr and adds directly to coordinates, so lr ∝ n^0 L^0.
- eps (= gradient coordinate size):
  - inside the blocks, n^-1·L^-1;
  - for the final `norm`, n^-1;
  - for `head.bias`, n^0.
- `norm1`'s gradient picks up W_qᵀ·dq once training aligns things, so its eps_trained is n^-1/2·L^-1.
- Weight decay: gains (init 1) give wd 0; zero-initialised biases give wd = −(their lr exponent).

**head** (10×n).
- Init std ∝ n^-1. The step through the random initial weights, W0·W0ᵀ ≈ σ²n, would otherwise blow up the output logits.
- lr ∝ √(10/n) ∝ n^-1/2.
- Gradient: ‖G‖ ~ √n.
- Weight decay: the trained Wh = Θ(1) against ‖Uh‖ ~ √n gives wd ∝ n^1/2.

**Knobs:** none.

## Checks

I ran a CPU float64 script implementing exactly the Muon and AdamW described, with the table applied. Results are log-log slopes over three sizes.
- **Width, at init (n = 64, 256, 1024):** activation scales are flat for the stream, qkv outputs, fc1 outputs, attention logits and output logits. Gradient slopes match eps_init to within ±0.1 (for example qkv 0.00, head +0.48, γ −1.08, cls −0.52). One step on each parameter class alone changes the output of the layer it feeds with slope about 0, except qkv. For qkv the outputs move as n^-0.5 while the attention-logit change stays flat (+0.09), which confirms lr ∝ n^-1/2.
- **Depth, at init (L = 2, 8, 32):** in-block gradients go as L^-1.0, γ gradients as L^0, inner outputs as L^0, and γ outputs and each block's effect on the output logits as L^-1. This check is what led me to revise `patch_embed`'s eps_init depth exponent to −1/2 (measured −0.54).
- **Depth, after 20 steps:** the `patch_embed` gradient slope moves to −0.15, consistent with eps_trained 0.
- **Trained regime:**
  - The k-bias gradient was about 1e-21 throughout, i.e. exactly zero.
  - Along width, the ratio of q to v gradients grew about 8× during 40 training steps. Its trend in width was not clean, so eps_trained for qkv, qkv.bias and norm1 rests on the derivation, not on a fit.
  - Along width, the trained runs gave no clean slopes: the loss saturates on a fixed batch of 4 random images.
  - Stream-driven attention-logit changes (for example from a `patch_embed` step) grew as about n^+0.4 at init. This is the limitation listed first under `open`.

## (b) Assumptions

- The depth scaling is the CompleteP / α=1 kind: every 1/L multiplier sits in the LayerScale init and lr, and nothing inside a block depends on L.
- The only q·k alignment counted is the one produced by the q/k parameters' own updates. Stream perturbations that pass through the random initial W_q are treated as un-aligned.
- The stream gradient keeps the maximal-update scale, Θ(1/n) per coordinate.
- When the fused qkv and its bias have parts of different scales, eps follows the dominant (q/k) part in the trained regime.
- Weight decay is measured on the output coordinates of the layer the parameter feeds; for zero-initialised parameters, P ~ T·lr.
- Batch, sequence length and step count are fixed, so no SDE rescaling is needed.

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "patch_embed.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "-1/2"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "patch_embed.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "cls_token": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "0"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "pos_embed": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1/2", "depth": "0"}, "eps_trained": {"width": "-1/2", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "blocks.*.norm1.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.qkv.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "1/2", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.qkv.bias": {"init_std": "zero", "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1/2", "depth": "-1"}, "wd": {"width": "1/2", "depth": "0"}},
  "blocks.*.attn.proj.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.proj.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls1.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.norm2.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.norm2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-1"}, "eps_trained": {"width": "0", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.mlp.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ls2.gamma": {"init_std": {"width": "0", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "1/2", "depth": "0"}, "eps_trained": {"width": "1/2", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "head.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "Fixed 1/sqrt(head_dim) attention with a fused qkv (one init std, criterion 1 forces q,k = Theta(1)): stream / LN changes that reach q through W_q0 (W_q0 W_q0^T ~ I) can align with keys and move logits by ~n^(1/2) (measured ~n^0.4 at init for a patch_embed step). No admissible coefficient fixes it without a separate small query init.", "family": "Strict reading would also put norm1.weight/bias lr at width -1/2; picked 0 (direct-update reading)."},
  {"what": "qkv weight decay: measured on q,k,v coordinates vs on attention logits", "family": "wd width exponent in [0, 1/2]; picked 0 (layer-output coordinates)"},
  {"what": "qkv.bias key part has exactly zero gradient (softmax shift invariance); Adam never moves it", "family": "any exponents for that slice; tensor-level values follow the q part"},
  {"what": "Mixed-scale fused tensors (qkv, qkv.bias): one eps for q/k and v parts of different trained scale", "family": "eps_trained width between the v-part (0 / -1) and q-part (+1/2 / -1/2) values; picked the dominant q part"},
  {"what": "LayerScale/branch-output symmetry (gamma*c, proj/fc2 / c)", "family": "gamma init & lr depth -1+a, proj/fc2 init std & lr depth -a, a in [0,1]; criterion 1 (branch outputs Theta(1) at init) and no extra multipliers pick a=0"},
  {"what": "LayerScale gamma init_std cell", "family": "gives the exponents of its constant init value (LAYERSCALE_INIT * L^-1)"}
 ],
 "assumptions": [
  "Depth: CompleteP-style alpha=1; every 1/L sits in LayerScale init and lr; nothing inside a block depends on L",
  "Muon step changes output by lr*||h|| (premises: order-one singular values, input energy captured), so lr ~ sqrt(fan_out/fan_in)",
  "Only q.k alignment from the q/k parameters' own updates is counted; stream-driven alignment through random W_q0 is treated as un-aligned",
  "Backward stream gradient keeps the maximal-update scale Theta(1/n) per coordinate; trained attention-probability gradients ~1/L (aligned), giving q/k gradients sqrt(n) above init",
  "patch_embed gradient at init sums L random-sign attention contributions (L^-1/2), coherent once trained",
  "Weight decay balance measured on the output coordinates of the layer P feeds; zero-initialised parameters grow to ~T*lr; head and gains use trained ||W h||",
  "Batch, sequence length, steps fixed; no SDE rescaling needed"
 ]}
```
