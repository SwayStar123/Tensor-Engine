# Model: Llama-style decoder-only language model

Pre-RMSNorm blocks (with gains) around causal multi-head attention with rotary position embeddings and a SwiGLU MLP, bias-free linears, untied token embedding and output head, final RMSNorm before the head. The source follows below this description.

## Optimizer

Lion: the sign of an interpolated momentum. Per parameter group the hyperparameters are **lr** and **wd**
(decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99). There is no eps. Weight decay is decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
m starts at zero. For every parameter (matrix or vector), with gradient G:

    U = sign(beta1 m + (1 - beta1) G)                  (entrywise sign)
    m <- beta2 m + (1 - beta2) G

(no bias correction). Answer "n/a" for eps.

## Axes

- **width** n: the model width (residual stream size). The number of attention heads stays fixed at 4, so the head
  dimension is n / 4 and grows with n. The MLP hidden size is floor(8 n / 3). Base width 32.
- **depth** L: the number of transformer blocks. Base depth 1.

Fixed along both axes: vocabulary 64, sequence length 16, batch size 4. The training step is one batch of shape
4 sequences x 16 positions (64 tokens per step, next-token cross-entropy averaged over them); this shape does not
change with either axis. RoPE base 10000, RMSNorm eps 1e-6 and the attention scale 1 / sqrt(head_dim) are as in the
source.

## Knobs

None. Every scalar constant of the source (`ATTN_RESIDUAL`, `MLP_RESIDUAL`, `attn_scale`, `NORM_EPS`, `ROPE_BASE`)
keeps exactly the value the source computes at every size. `INIT_STD` is only the base init std: each parameter's
init std, lr, eps (where it exists) and weight decay may scale.

## Parameters

Blocks repeat as `blocks.*`. Shapes are torch storage shapes.

- `tok_emb.weight`: token embedding table, 64 x n (vocab x width), normal init.
- `blocks.*.attn_norm.weight`: RMSNorm gain before attention, length n, init 1.
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: query / key / value projections,
  n x n each (4 heads of size n / 4), normal init.
- `blocks.*.attn.o.weight`: attention output projection, n x n, normal init.
- `blocks.*.mlp_norm.weight`: RMSNorm gain before the MLP, length n, init 1.
- `blocks.*.mlp.gate.weight`, `blocks.*.mlp.up.weight`: SwiGLU gate and up projections, floor(8n/3) x n, normal init.
- `blocks.*.mlp.down.weight`: SwiGLU down projection, n x floor(8n/3), normal init.
- `final_norm.weight`: final RMSNorm gain, length n, init 1.
- `lm_head.weight`: untied output head, 64 x n (vocab x width), normal init.
