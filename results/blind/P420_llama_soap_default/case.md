# Model: Llama-style decoder-only language model

Pre-RMSNorm blocks (with gains) around causal multi-head attention with rotary position embeddings and a SwiGLU MLP, bias-free linears, untied token embedding and output head, final RMSNorm before the head. The source follows below this description.

## Optimizer

SOAP: Adam run in the eigenbases of two Kronecker factors of the gradient's second moment. Per parameter group the
hyperparameters are **lr**, **eps** and **wd** (decoupled decay); betas are fixed at (beta1, beta2) = (0.9, 0.99),
and the eigenbases are refreshed every 10 steps (fixed). Weight decay is decoupled and applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at zero.

For a matrix parameter with gradient G (torch storage layout: rows x cols):

    L <- beta2 L + (1 - beta2) G G^T                  (rows x rows)
    R <- beta2 R + (1 - beta2) G^T G                  (cols x cols)
    m <- beta1 m + (1 - beta1) G
    if (t - 1) % 10 == 0:
        Q_L <- eigenvectors of (L + eps I)
        Q_R <- eigenvectors of (R + eps I)
    G' = Q_L^T G Q_R
    v <- beta2 v + (1 - beta2) G' * G'                (entrywise; v stays in the rotated coordinates)
    m' = Q_L^T (m / (1 - beta1^t)) Q_R
    U = Q_L [ m' / (sqrt(v / (1 - beta2^t)) + eps) ] Q_R^T     (entrywise division)

For a vector parameter (the RMSNorm gains) the update is Adam's: `m <- beta1 m + (1 - beta1) g`,
`v <- beta2 v + (1 - beta2) g^2`, `U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every matrix parameter
with fans f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per token use, so its rank is
  r = min(tokens per step, f_in, f_out), with tokens per step the fixed 64 of the step shape below (for the embedding
  table the distinct ids read in the step also cap it). Its inputs and backward signals span those r directions.
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value.
- Diagonal in the eigenbases: within the second moment's memory (about 1 / (1 - beta2) steps) and the 10-step
  refresh window, the gradient stays diagonal in the eigenbases Q_L, Q_R to within eps (signal-dominated: the rotated
  gradient has no off-diagonal noise above eps), so in the rotated basis the update acts on the gradient's own
  singular directions.
- Numerics: eps stays above the roundoff the eigendecomposition leaves off that diagonal, and a repeated eigenvalue's
  arbitrary eigenbasis (the statistics' null space) changes no scaling.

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
