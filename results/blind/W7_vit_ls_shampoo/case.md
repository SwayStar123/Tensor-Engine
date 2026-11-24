## Case: Vision Transformer with LayerScale (CaiT / DeiT-III style)

A ViT classifier: a strided convolution embeds 4x4 patches, a learned class token is prepended, a learned position
embedding is added, then L pre-LayerNorm blocks, a final LayerNorm, and a linear head on the class token's output.
Each block has two residual branches, multi-head self-attention and a GELU MLP (width -> 4 x width -> width), each
read through its own LayerNorm and multiplied, before it is added to the residual stream, by a learnable per-channel
LayerScale vector (`ls1.gamma`, `ls2.gamma`, every entry initialised to the constant `LAYERSCALE_INIT`):
`x <- x + gamma_1 * attn(norm1(x))`, `x <- x + gamma_2 * mlp(norm2(x))`. Attention uses one fused query / key / value
projection (`qkv`, rows ordered q, k, v), split into the heads as in the source. Loss: cross-entropy on the 10 classes,
averaged over the batch.

### Optimizer

Shampoo with inverse fourth roots (no grafting), for every parameter the list below calls a matrix; Adam for every
other parameter. Each parameter tensor is its own parameter group with its own **lr**, **eps** and **wd** (decoupled
decay); betas are fixed at (beta1, beta2) = (0.9, 0.99), and the inverse roots are recomputed every 10 steps (fixed).
Weight decay is decoupled and applied first, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below.
Step t = 1, 2, ...; all states start at zero.

**Matrices.** Each is updated as one 2-d matrix G (its gradient) of shape rows x cols:

- `patch_embed.weight` as an n x 48 matrix (output channel x (input channel, kernel row, kernel column) flattened);
- `cls_token` as an n x 1 matrix (a single column);
- `pos_embed` as a 5 x n matrix (position x feature; the update below is the same for its transpose, with L and R
  exchanged);
- `blocks.*.attn.qkv.weight` as ONE 3n x n matrix (the q, k and v rows share one L and one R, as stored);
- `blocks.*.attn.proj.weight` (n x n), `blocks.*.mlp.fc1.weight` (4n x n), `blocks.*.mlp.fc2.weight` (n x 4n),
  `head.weight` (10 x n).

For such a matrix:

    L <- beta2 L + (1 - beta2) G G^T                  (rows x rows)
    R <- beta2 R + (1 - beta2) G^T G                  (cols x cols)
    m <- beta1 m + (1 - beta1) G
    if (t - 1) % 10 == 0:
        P_L <- (L / (1 - beta2^t) + eps I)^(-1/4)     (by eigendecomposition; eigenvalues clamped below at eps)
        P_R <- (R / (1 - beta2^t) + eps I)^(-1/4)
    U = P_L (m / (1 - beta1^t)) P_R

So the matrices' eps is added to the eigenvalues of the two Gram statistics L and R (it is the same eps in both), and
the update's norm is whatever the two inverse roots leave: it is not rescaled to the norm of any other update.

**Every other parameter** (biases, LayerNorm gains and biases, the LayerScale vectors) takes Adam with the same betas:
`m <- beta1 m + (1 - beta1) g`, `v <- beta2 v + (1 - beta2) g^2`,
`U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)`.

**Given premises on the gradient (facts of this task, not something to derive).** For every matrix above, with fans
f_in and f_out:

- Rank: each step's gradient is a sum of one outer-product term per use of the parameter in the step (per token it
  acts on: 20 per step for the blocks' matrices, 16 for `patch_embed.weight`, which sees only the 4 x 4 patches, 4
  for `head.weight`, which reads only the class tokens; `cls_token` and `pos_embed` are read once per image at each
  of their rows), so its rank is r = min(those uses, f_in, f_out). Its inputs and backward signals span those r
  directions. Past the first step the moments' history can add fresh directions, by at most a fixed factor that does
  not grow with width or depth, never above min(f_in, f_out).
- Flat spectrum: the gradient's r nonzero singular values are comparable (its Frobenius norm is spread evenly over
  them); eps is to be sized against such a typical singular value (in the units of the quantity it is added to).
- Diagonal in the eigenbases: within the statistics' memory (about 1 / (1 - beta2) steps) and the 10-step refresh
  window, the gradient stays diagonal in the eigenbases of L and R to within eps (signal-dominated: no fresh
  direction for a cached inverse root to amplify), so the update acts on the gradient's own singular directions.
- Row slices: the q, k and v row slices of a fused `qkv.weight` gradient have comparable spectra (none much narrower
  than the others), so the one shared L and R serve the three alike.
- Attained step: the update is not shrunk by cancellation; on the directions carrying the input's energy the
  statistics' eigenvalues are not below eps.

### Axes

- `width` (n): the hidden size. Grows: the residual stream, the patch-embedding output channels, the class token and
  position embedding's feature size, the fused q / k / v rows (3n) and the output projection, the MLP hidden size
  (4n), every LayerNorm and LayerScale vector, the head's input. The number of attention heads stays fixed at 2, so
  the head dimension is n / 2 (attention uses the standard softmax(q k^T / sqrt(head_dim)) scaling of
  `F.scaled_dot_product_attention`, as written in the source).
- `depth` (L): the number of blocks.
- Fixed: image size 8 x 8, 3 channels, patch size 4 (4 patches + 1 class token = 5 tokens), 10 classes, MLP ratio 4,
  LayerNorm eps 1e-6, batch size 4, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 images (4 x 3 x 8 x 8),
  i.e. 20 token uses per step.

### Knobs

None. The source's scalar constants (the attention scale 1 / sqrt(head_dim), `LN_EPS`, `MLP_RATIO`) keep exactly the
value the source computes at every size, and the residual branches are added as written (scaled only by the trained
LayerScale vectors). `INIT_STD` and `LAYERSCALE_INIT` are only the base init values: each parameter's init (std, or
the LayerScale vectors' constant value), lr, eps and wd may scale.

### Parameters

Blocks repeat as `blocks.*`. Shapes are torch storage shapes.

- `patch_embed.weight`: patch-embedding convolution kernel, n x 3 x 4 x 4 (matrix); `patch_embed.bias`: n.
- `cls_token`: class token, 1 x 1 x n (matrix).
- `pos_embed`: position embedding, 1 x 5 x n (matrix).
- `blocks.*.norm1.weight`, `blocks.*.norm1.bias`: pre-attention LayerNorm gain and bias, n each.
- `blocks.*.attn.qkv.weight`: fused query / key / value projection, 3n x n (matrix); `blocks.*.attn.qkv.bias`: 3n.
- `blocks.*.attn.proj.weight`: attention output projection, n x n (matrix); `blocks.*.attn.proj.bias`: n.
- `blocks.*.ls1.gamma`: LayerScale of the attention branch, n.
- `blocks.*.norm2.weight`, `blocks.*.norm2.bias`: pre-MLP LayerNorm gain and bias, n each.
- `blocks.*.mlp.fc1.weight`: MLP input projection, 4n x n (matrix); `blocks.*.mlp.fc1.bias`: 4n.
- `blocks.*.mlp.fc2.weight`: MLP output projection, n x 4n (matrix); `blocks.*.mlp.fc2.bias`: n.
- `blocks.*.ls2.gamma`: LayerScale of the MLP branch, n.
- `norm.weight`, `norm.bias`: final LayerNorm gain and bias, n each.
- `head.weight`: classification head, 10 x n (matrix); `head.bias`: 10.
