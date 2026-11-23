## Case: GPT-NeoX / Pythia-style decoder-only language model (parallel attention + MLP residual)

Each layer computes `x = x + attention(input_layernorm(x)) + mlp(post_attention_layernorm(x))`: the attention and MLP
branches read the same stream through their own LayerNorms and are added to it together. Attention uses rotary
position embeddings on the first quarter of each head's features (the rest pass through unrotated), causal masking
and score scale `1/sqrt(head_dim)`. LayerNorms have gain and bias; the MLP is `Linear -> GELU -> Linear` with biases;
the input embedding and output unembedding are separate (untied) matrices; a final LayerNorm precedes the
unembedding.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor; each group has its own `lr`, `eps` and
`weight_decay`; `betas = (0.9, 0.95)` fixed for every group; no AMSGrad. Per entry, with gradient `g` at step `t`:

    m <- beta1 * m + (1 - beta1) * g
    v <- beta2 * v + (1 - beta2) * g^2
    P <- P * (1 - lr * wd)
    P <- P - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

### Axes

- `width` (n): the model width (`Model(width=...)`), i.e. the embedding / residual-stream size. The number of
  attention heads is fixed at 4, so the head dimension is n/4 and grows; the number of rotated features per head is
  a quarter of the head dimension (n/16) and grows; the MLP hidden size is 4n. Base width 32.
- `depth` (L): the number of layers (`Model(depth=...)`). Base depth 1.

Fixed: vocabulary 64, sequence length 16, batch size 2 (a training step reads token ids of shape (2, 16)), head count
4, rotary fraction and base, LayerNorm epsilon, number of training steps.

### Knobs

None: the source has no scalar that may be rescaled. The attention score scale `1/sqrt(head_dim)`, the rotary
settings and the LayerNorm epsilon are part of the architecture and stay exactly as written; only per-parameter
init std, lr, eps and weight decay may change.

### Parameters

- `embed_in.weight`: vocabulary x n embedding table.
- `layers.*.input_layernorm.weight`, `layers.*.input_layernorm.bias`: length-n gain and bias of the LayerNorm before
  attention.
- `layers.*.post_attention_layernorm.weight`, `layers.*.post_attention_layernorm.bias`: length-n gain and bias of the
  LayerNorm before the MLP (it reads the same stream as the attention branch).
- `layers.*.attention.query.weight`, `layers.*.attention.key.weight`, `layers.*.attention.value.weight`: n x n
  projections; `layers.*.attention.query.bias`, `layers.*.attention.key.bias`, `layers.*.attention.value.bias`:
  length-n biases.
- `layers.*.attention.dense.weight`: n x n attention output projection; `layers.*.attention.dense.bias`: length n.
- `layers.*.mlp.dense_h_to_4h.weight`: 4n x n; `layers.*.mlp.dense_h_to_4h.bias`: length 4n.
- `layers.*.mlp.dense_4h_to_h.weight`: n x 4n; `layers.*.mlp.dense_4h_to_h.bias`: length n.
- `final_layer_norm.weight`, `final_layer_norm.bias`: length n.
- `embed_out.weight`: vocabulary x n unembedding (no bias).
