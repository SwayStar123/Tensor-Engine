## Case: Qwen3-style decoder-only language model (grouped-query attention with per-head QK-norm)

A pre-norm decoder-only transformer: token embedding, `depth` residual blocks, final RMSNorm, untied linear output
head (the head does not share the embedding's weights). Each block is
`x = x + attn(attn_norm(x))`, then `x = x + mlp(mlp_norm(x))`, plain residual sums with no multiplier. No biases.

Attention: grouped-query attention. There are `width / HEAD_DIM` query heads and `width / (HEAD_DIM * GROUP)` key/value
heads; each key/value head is shared (by `repeat_interleave`) by a group of `GROUP = 2` consecutive query heads.
Queries and keys are each passed, per head and per position, through an RMSNorm over the head dimension with its own
learned gain of length `HEAD_DIM` (`q_norm`, `k_norm`; one gain vector shared by all heads of the layer), then RoPE
is applied, then causal softmax attention with score scale `1/sqrt(HEAD_DIM)`. Values are not normalised. The MLP is
SwiGLU with hidden size `3 * width`. All RMSNorms use eps = 1e-6 (fixed). The source's `__init__` sets the base init:
every Linear and Embedding weight normal(0, 0.02), every RMSNorm gain ones.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each group having its own `lr`, `eps` and
`weight_decay`; betas fixed at (0.9, 0.95). Per parameter P with gradient g, at step t:

    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g**2
    P = P * (1 - lr * wd)
    P = P - lr * (m / (1 - beta1**t)) / (sqrt(v / (1 - beta2**t)) + eps)

Loss: mean cross-entropy of the next-token logits over all batch x positions.

### Axes

- **width** n (base 32): the model width. The head dimension `HEAD_DIM = 8` is fixed, so the number of query heads
  (n / 8) grows with width, and the number of key/value heads (n / 16) grows proportionally (the group size
  `GROUP = 2` is fixed). The MLP hidden size is 3n. The QK-norm gains keep length 8.
- **depth** L (base 1): the number of residual blocks; every block is identical in shape.

Fixed: vocabulary 64, sequence length 16, batch size 2 (one training step reads a batch of 2 sequences x 16 positions
of token ids), number of training steps, head dimension, group size, RoPE base, norm eps.

### Knobs

None. The source has no rescalable multiplier: the residual sums, the attention score scale `1/sqrt(HEAD_DIM)` (a
constant here, since the head dimension is fixed), the RoPE tables and the norm eps all stay exactly as written. Only
the per-parameter init std, lr, eps and weight decay are to be given.

### Parameters

- `embed.weight`: token embedding, 64 rows (vocabulary) x n columns.
- `blocks.*.attn_norm.weight`: RMSNorm gain before attention, length n.
- `blocks.*.attn.q.weight`: query projection, (n/8 heads x 8) = n outputs x n inputs.
- `blocks.*.attn.k.weight`: key projection, (n/16 heads x 8) = n/2 outputs x n inputs.
- `blocks.*.attn.v.weight`: value projection, (n/16 heads x 8) = n/2 outputs x n inputs.
- `blocks.*.attn.q_norm.weight`: query QK-norm gain over the head dimension, length 8 (shared by all query heads).
- `blocks.*.attn.k_norm.weight`: key QK-norm gain over the head dimension, length 8 (shared by all key heads).
- `blocks.*.attn.o.weight`: attention output projection, n outputs x n inputs.
- `blocks.*.mlp_norm.weight`: RMSNorm gain before the MLP, length n.
- `blocks.*.mlp.gate.weight`: SwiGLU gate projection, 3n outputs x n inputs.
- `blocks.*.mlp.up.weight`: SwiGLU up projection, 3n outputs x n inputs.
- `blocks.*.mlp.down.weight`: SwiGLU down projection, n outputs x 3n inputs.
- `norm.weight`: final RMSNorm gain, length n.
- `head.weight`: untied output head, 64 outputs (vocabulary) x n inputs.
