# Width and depth scaling rules for the post-norm BERT encoder with tied MLM head (AdamW)

This is a derivation only; I did not run numerical checks. Exponents are written as (width, depth).

## Conventions

- An AdamW step moves every entry of P by about `lr`, and the update is aligned with the input it acts on. An n×n weight therefore moves each output coordinate by about `n · lr · (input coordinate size)`.
- Stream and hidden coordinates are Θ(1), because every LayerNorm output has gain about 1.
- The loss is a mean over a fixed batch, so dL/dlogit is Θ(1).

## (a) Derivation per parameter class

**Backward scales.** These set eps (rule 4: eps ∝ typical |g|).
- The decoder entries are Θ(1/n) (see below) and there are only 32 logits, so dL/d(stream coordinate) = Θ(1/n). This is preserved through the blocks and LayerNorms, and is independent of L.
- Branch outputs enter the stream directly, so the gradient at a branch output is 1/n.
- Inside a branch, the gradient passes back through `o` or `fc2`, whose scale is 1/L. So the gradient at v, at the fc1 pre-activations and at the GELU outputs is 1/(nL).

**Tied token table, and pos/type embeddings.**
- As decoder: the logit change per step is n·lr, so lr ∝ n⁻¹.
- As embedding: `emb_norm` makes the forward pass invariant to the embedding scale σ, so the learning speed is the relative change lr/σ. Requiring that to be Θ(1) gives σ ∝ n⁻¹.
- Init logits are then about n⁻¹ᐟ² (the usual μP vanishing output). Trained logits are Θ(1).
- pos and type embeddings must stay comparable to tok inside the sum, so they take the same exponents.
- Gradient: the decoder use gives dlogit·h = Θ(1). The embedding use gives (1/n)/rms(x) = (1/n)/(1/n) = Θ(1). The two uses are balanced, so eps is (0, 0).
- Decay: lr·wd·(W h) with W h = Θ(1), against an update effect of n·lr = Θ(1), gives wd ∝ n.
- No depth dependence.

**Ordinary hidden weights (`v`, `fc1`, `head.dense`).**
- Init n⁻¹ᐟ², lr n⁻¹, wd n⁺¹ (so lr·wd is fixed, since the pre-activation and its per-step change are both Θ(1)).
- eps: n⁻¹ for `head.dense`; n⁻¹L⁻¹ for `v` and `fc1`, which sit behind a 1/L projection.
- Their biases: zero init, lr n⁰, wd n⁰, and the same eps as their weight.

**Query and key.**
- The score scale is fixed at 1/√d. Once q aligns with k, q·k/√d ≈ √d·|q_i||k_i|, so stability needs q_i·k_i ≈ n⁻¹ᐟ².
- The symmetric choice is q and k coordinates of n⁻¹ᐟ⁴ for both init and per-step update: init std n⁻³ᐟ⁴, lr n⁻⁵ᐟ⁴, wd n⁵ᐟ⁴.
- Init scores are about n⁻¹ᐟ², and a step changes them by Θ(1).
- Biases: lr n⁻¹ᐟ⁴, wd n¹ᐟ⁴.
- Gradient: dL/dscore ≈ Σ_i dL/dy_i · v_i ≈ n · 1/(nL) = 1/L (aligned). Then dL/dq_i ≈ (1/L) · k_i/√d ≈ n⁻³ᐟ⁴L⁻¹. So eps is (−3/4, −1) for the q and k weights and biases.
- No depth exponent on init or lr.

**Branch-output weights (`attn.o`, `ffn.fc2`).**
- Rule 3 requires each branch to be Θ(1/L). With no multiplier available, the scale goes in these weights: init n⁻¹ᐟ²L⁻¹.
- A step must also move the branch by 1/L, so n·lr = 1/L and lr is n⁻¹L⁻¹.
- wd is n·L, so lr·wd is fixed.
- The gradient is (1/n)·Θ(1), so eps is n⁻¹L⁰.
- Biases are added straight to the stream: lr L⁻¹, wd L⁺¹, eps n⁻¹.
- Inner parameters (q, k, v, fc1) keep Θ(1) feature updates. These reach the stream through the 1/L projection, giving Θ(1/L) per block and Θ(1) in total, so no block goes lazy.

**Block LayerNorms (`attn_norm`, `ffn_norm`).**
- These sit on the stream, and there are 2L of them. A gain or bias step of `lr` changes the stream by `lr`, so lr ∝ L⁻¹.
- Gradient is dL/dy · x̂ = 1/n, so eps is n⁻¹L⁰.
- Gain decay: the gain stays about 1, so decay moves the stream by lr·wd·1 against an update of lr. That gives wd (0, 0).
- Bias decay: the bias is zero-init, so its magnitude is about lr ≈ 1/L. Decay of lr·wd·(1/L) against an update of lr gives wd L⁺¹.

**`emb_norm` and `head.norm`.** Single layers: lr (0, 0), eps (−1, 0), wd (0, 0).

**`head.decoder.bias`.** lr (0, 0), eps (0, 0) because the gradient is dL/dlogit, wd (0, 0).

**Weight-decay reading used.** For zero-init parameters, I take |P| to be the accumulated update, which is ∝ lr, so wd ∝ 1/lr. For gains, I take |P| ≈ 1; decay pulls towards 0 rather than towards the init value of 1, so rule 5 is only loosely meaningful there.

## (b) Assumptions and open directions

Assumptions:
- AdamW is in the sign-like regime, with eps well below |g| at the base size.
- Updates are fully aligned with their inputs, and q is aligned with k after training.
- The pre-`o` gradient is aligned with v, so dL/dscore is Θ(1/L) rather than its unaligned init value, which is smaller by n⁻¹ᐟ².
- `LN_EPS = 1e-12` is negligible even with n⁻¹ embeddings; this fails once n · 0.02 · (32/n) approaches 1e-6, which is far out of range.
- Batch, sequence length, vocabulary and step count are fixed.

Open directions:
- **q/k split.** Any q coordinate scale n⁻ᵃ with k at n^(a−1/2), a ∈ [0, 1/2], works. Then W_q has init n^(−1/2−a) and lr n^(−1−a); W_k has init n^(−1+a) and lr n^(−3/2+a). I picked a = 1/4. The alternative "init n⁻¹ᐟ², lr n⁻³ᐟ²" keeps scores Θ(1) at init but leaves W_q and W_k lazy (bilinear term vanishes).
- **v/o trade-off.** The attention branch is bilinear in (W_v, W_o), so the L⁻¹ (or any n⁻ᶜ) can move between them. I put it all on `o` so that v stays Θ(1). For the FFN, GELU pins fc1, so there is no freedom.
- **Embedding init.** The forward pass is scale-invariant through `emb_norm`; only the tie to the decoder and the requirement lr/σ = Θ(1) fix σ ∝ n⁻¹.
- **LayerNorm gain wd.** As noted above, the criterion is ambiguous; I used (0, 0).

## (c) JSON

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "tok_emb.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "pos_emb.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "type_emb.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "emb_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "emb_norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.q.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.k.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "blocks.*.attn.v.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.attn.q.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.k.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "blocks.*.attn.v.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn.o.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "blocks.*.attn.o.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.attn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.attn_norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.ffn.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "blocks.*.ffn.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ffn.fc2.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "blocks.*.ffn.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "blocks.*.ffn_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "blocks.*.ffn_norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "head.dense.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "0"}},
  "head.dense.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "head.decoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "Split of the n^(-1/2) query-key suppression forced by the fixed 1/sqrt(head_dim) score scale", "family": "q coords n^(-a), k coords n^(a-1/2), a in [0,1/2]: W_q init n^(-1/2-a), lr n^(-1-a), wd n^(1+a), eps n^(a-1); W_k init n^(-1+a), lr n^(-3/2+a), wd n^(3/2-a), eps n^(-1/2-a); biases lr n^(-a) / n^(a-1/2). Picked a=1/4 (symmetric)."},
  {"what": "Attention branch is bilinear in (W_v, W_o): the 1/L branch scale (and any width factor) can move between v and o", "family": "v coords L^(-b), o weights L^(-(1-b)), b in [0,1], with init/lr/wd/eps shifted accordingly. Picked b=0 so v features stay Theta(1). No such freedom in the FFN because GELU pins fc1."},
  {"what": "Embedding init scale is forward-degenerate because of emb_norm", "family": "Any common scale sigma for tok/pos/type gives the same forward pass; the decoder tie (lr n^-1) plus relative update lr/sigma = Theta(1) selects sigma ~ n^-1. sigma ~ n^(-1/2) would give Theta(1) init logits but a lazy embedding."},
  {"what": "Weight decay on LayerNorm gains (const init 1, decay pulls to 0) and on zero-init biases", "family": "Gains: |P| ~ 1, so wd exponent equals 0 on both axes. Zero-init biases: |P| ~ accumulated updates ~ lr, so wd ~ 1/lr. Other readings shift only these wd entries."}
 ],
 "assumptions": [
  "AdamW in the sign-like regime: per-entry step ~ lr, eps small relative to |g| at base size",
  "Updates fully aligned with their inputs; q aligned with k after training; pre-o gradient aligned with v",
  "Stream coordinates Theta(1) from LayerNorm; dL/dlogit Theta(1); dL/dstream ~ 1/n because decoder entries ~ 1/n",
  "Branch scale 1/L carried by o.weight and fc2.weight (no multipliers), so gradients inside a branch carry an extra 1/L",
  "eps exponent = exponent of the typical gradient entry of that parameter in the trained (aligned) regime",
  "wd criterion read as lr*wd*|P-effect| ~ per-step update effect; zero-init parameters have magnitude ~ lr, gains ~ 1",
  "LN_EPS=1e-12 negligible relative to embedding variance at all sizes considered",
  "Batch, sequence length, vocab, number of steps fixed; betas fixed"
 ]}
```
