# Width/depth scaling rules for the GPT-NeoX-style model (AdamW, no multipliers)

I derived these on paper only; I did not run any numerical checks. Notation: n is width, L is depth, x̂ is a LayerNorm output (coordinates Θ(1)), and d = n/4 is the head dimension.

Two facts drive everything:

- **Adam step size.** Adam's step per entry is about `lr`, independent of gradient scale. An n_in-wide matrix update aligned with its Θ(1) input therefore moves each output coordinate by `lr · n_in`, and a bias or gain moves it by `lr`.
- **Depth without a multiplier.** There is no branch multiplier, so the 1/L per block must be carried by the two tensors that write to the stream (`attention.dense`, `mlp.dense_4h_to_h`) and their biases. Because Adam is scale-invariant, this reproduces a 1/L branch multiplier exactly.

## (a) Derivation per parameter class

**Embedding `embed_in.weight`**
- Stream coordinates must be Θ(1), so std is n⁰ and lr is n⁰ (one step moves a coordinate by `lr`).
- The stream gradient is `W_Uᵀδ` passed through the LayerNorm, about n⁻¹ per coordinate, so eps is n⁻¹.
- No depth dependence: the branches are 1/L perturbations, so stream gradients are L⁰.

**Unembedding `embed_out.weight`**
- A step changes logits by `lr · n`, so lr is n⁻¹.
- Init std is n⁻¹, the scale of trained entries; logits are about n^-1/2 at init and Θ(1) after training.
- The gradient is `δ · zᵀ` with both factors Θ(1), so eps is n⁰.

**LayerNorm gains and biases (all three kinds)**
- They act per coordinate on Θ(1) quantities, so lr is n⁰ L⁰ and the init is kept.
- Final LayerNorm: the gradient is n⁻¹ per coordinate, so eps is n⁻¹ L⁰.
- In-block LayerNorms: the gradient arrives through the branch, n⁻¹ L⁻¹ (see below), so eps is n⁻¹ L⁻¹.

**Inner hidden matrices `value.weight`, `dense_h_to_4h.weight` (fan-in n)**
- Θ(1) pre-activations give std n^-1/2; a Θ(1) feature change per step gives lr n⁻¹.
- Depth exponent of lr is 0: a Θ(1) change of in-block features changes the stream by only 1/L through the small write weights, which is the non-lazy requirement.
- The gradient into branch-internal activations is `W_writeᵀ · dx`, about n⁻¹ L⁻¹, both at init (random sum) and after training (aligned sum), so eps is n⁻¹ L⁻¹.
- Their biases: lr n⁰ L⁰, eps n⁻¹ L⁻¹.

**Stream-writing matrices `attention.dense.weight`, `mlp.dense_4h_to_h.weight`**
- The block output must be Θ(1/L), so std is n^-1/2 L⁻¹.
- A step moves the stream by `lr · n`, which must be 1/L, so lr is n⁻¹ L⁻¹.
- The gradient is `dx · hᵀ`, about n⁻¹ with no L factor (the parameter itself carries the 1/L), so eps is n⁻¹ L⁰.
- Their biases add straight to the stream: lr n⁰ L⁻¹, eps n⁻¹ L⁰.

**Query and key (the fixed 1/√d score scale is the non-standard part)**
- With Θ(1) query and key coordinates, aligned q·k/√d would grow like √n. Stability needs (q coordinate) × (k coordinate) to be about n^-1/2.
- Symmetric choice: both coordinates are n^-1/4, so weight std is n^-3/4.
- The update `Δq = lr · n`, aligned with k, changes the logit by `√n · lr · n · n^-1/4`, which must be Θ(1), so lr is n^-5/4. The update then has the same n^-1/4 scale as the init.
- Biases add directly to q and k, so their lr is n^-1/4.
- Depth exponents are 0 (in-block features).
- In the aligned regime the logit gradient is `(v − v̄)·dy`, about L⁻¹. Then dq is `L⁻¹ · n^-1/4 / √n`, so eps for weights and biases is n^-3/4 L⁻¹.
- Logits are about n^-1/2 at init (uniform attention) and Θ(1) after training.

**Weight decay**
- Under criterion 5, the decay effect is `lr · wd · (trained output scale)` and the update effect is Θ(trained output scale) by maximal update.
- So `lr · wd` is size-invariant for every tensor: the wd exponent is minus the lr exponent.
- For zero-initialised biases I read "P" as its trained magnitude, which has the same exponent as lr; this gives the same rule.

## (b) Assumptions

- Updates are aligned with their inputs, and queries align with keys after training.
- Eps is matched to the gradient scale in the trained (aligned) regime.
- Head count is fixed, so d ∝ n; RoPE is orthogonal and changes no scale.
- The loss derivative with respect to logits is Θ(1).
- The Θ(1/L)-per-block regime is used, as the task specifies (not 1/√L).

## (c) Answer

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "embed_in.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.input_layernorm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.input_layernorm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.post_attention_layernorm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.post_attention_layernorm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.attention.query.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "layers.*.attention.key.weight": {"init_std": {"width": "-3/4", "depth": "0"}, "lr": {"width": "-5/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "5/4", "depth": "0"}},
  "layers.*.attention.value.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.attention.query.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "layers.*.attention.key.bias": {"init_std": "zero", "lr": {"width": "-1/4", "depth": "0"}, "eps": {"width": "-3/4", "depth": "-1"}, "wd": {"width": "1/4", "depth": "0"}},
  "layers.*.attention.value.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.attention.dense.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "layers.*.attention.dense.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "layers.*.mlp.dense_h_to_4h.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "1", "depth": "0"}},
  "layers.*.mlp.dense_h_to_4h.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.mlp.dense_4h_to_h.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "-1", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "1", "depth": "1"}},
  "layers.*.mlp.dense_4h_to_h.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "final_layer_norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "final_layer_norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "embed_out.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1", "depth": "0"}, "eps": {"width": "0", "depth": "0"}, "wd": {"width": "1", "depth": "0"}}
 },
 "open": [
  {"what": "Query/key split of the n^-1/2 needed to offset the fixed 1/sqrt(head_dim) score scale", "family": "q coords ~ n^-a, k coords ~ n^-(1/2-a), 0<=a<=1/2: query.weight std n^(-1/2-a), lr n^(-1-a), eps n^(-1+a), wd n^(1+a), query.bias lr n^-a; key.weight std n^(-1+a), lr n^(-3/2+a), eps n^(-1/2-a), wd n^(3/2-a), key.bias lr n^(-1/2+a). Init std may also be smaller (down to zero for one of them). Picked a=1/4 (symmetric)."},
  {"what": "eps for query/key weights and biases: init vs trained gradient scale", "family": "At init the logit gradient (v.dy) is unaligned, so gradients are n^-1/2 smaller (width -5/4); trained/aligned gives -3/4. Picked the trained value."},
  {"what": "key.bias entries on the unrotated 3/4 of each head", "family": "A key shift common to all positions cancels in the softmax, so these entries have exactly zero gradient and any lr/eps/wd is admissible. Only the rotated n/16 features per head receive gradient. Given the same exponents as query.bias."},
  {"what": "embed_out init std", "family": "Any std <= n^-1 (including zero) gives the same limit. Std n^-1/2 is also stable (Theta(1) logits at init) but makes stream gradients n^-1/2, shifting every upstream eps by +1/2. Picked -1."},
  {"what": "Residual-stream scale gauge (every read goes through a LayerNorm)", "family": "embed_in std and lr times n^c, with the std and lr of dense.weight, dense_4h_to_h.weight and their biases times n^c, and upstream gradients/eps times n^-c. Picked c=0."},
  {"what": "Init std of the stream-writing weights", "family": "Any std <= n^-1/2 L^-1 (including zero) satisfies the Theta(1/L)-per-block condition after training. Picked the boundary so blocks contribute 1/L at init."},
  {"what": "Weight decay for zero-initialised biases and const LayerNorm gains", "family": "Criterion 5 read with P at its trained magnitude (same exponent as lr for biases), giving wd exponent = -(lr exponent), i.e. lr*wd size-invariant for every tensor."}
 ],
 "assumptions": [
  "Adam per-entry step is ~lr regardless of gradient scale; updates are aligned with their inputs, so a matrix step moves outputs by lr*fan_in",
  "After training, queries align with keys, so q.k ~ d*|q_i||k_i|",
  "eps is matched to the gradient scale in the trained (aligned) regime; dL/dlogits is Theta(1)",
  "Depth regime is Theta(1/L) per block, emulated through the stream-writing weights and biases because no multiplier may be added",
  "Head count is fixed so head_dim scales with n; RoPE is orthogonal and does not change scales; the parallel attention+MLP layout does not change any exponent",
  "MLP hidden size 4n scales with n, so fan-in 4n and fan-in n have the same exponents",
  "Derivation only; not checked numerically"
 ]}
```
