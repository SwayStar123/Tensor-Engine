# Model: Llama-style decoder-only language model

Pre-RMSNorm blocks (with gains) around causal multi-head attention with rotary position embeddings and a SwiGLU MLP, bias-free linears, untied token embedding and output head, final RMSNorm before the head. The source follows below this description.

## Optimizer

Adafactor with a factored second moment, first-moment momentum and update clipping, at an absolute step size. Per
parameter group the hyperparameters are **lr**, **eps** and **wd** (decoupled decay); betas are fixed at
(beta1, beta2) = (0.9, 0.99) and the clipping threshold at d = 1. Weight decay is decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at
zero.

For a matrix parameter with gradient G (rows x cols; the rule is symmetric under transposition):

    S = G * G + eps                                    (eps added to every squared entry: Adafactor's eps1)
    m <- beta1 m + (1 - beta1) G
    r <- beta2 r + (1 - beta2) S 1                     (row sums, length rows)
    c <- beta2 c + (1 - beta2) 1^T S                   (column sums, length cols)
    V = r c^T / sum(r)
    U = (m / (1 - beta1^t)) / sqrt(V / (1 - beta2^t))  (entrywise)
    U <- U / max(1, RMS(U) / d)                        (RMS over all entries of U)

A vector parameter (the RMSNorm gains) runs the same rule as a 1 x n matrix, so V reduces to the per-entry EMA of
g^2 + eps and the clip uses the vector's RMS.

What this variant is not: no relative step size (the lr is not multiplied by RMS(P) and has no time schedule), no
second eps (eps2), no decaying beta2 schedule (beta2 is the constant above, with bias correction), and the
momentum is applied before the normalisation (the clip acts on m_hat / sqrt(V_hat)).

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
