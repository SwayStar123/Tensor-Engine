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

Muon for every parameter the list below calls a matrix, AdamW for every other parameter, each parameter tensor in its
own parameter group with its own **lr**, **eps** and **wd**. Weight decay is decoupled and applied first,
`P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...; all states start at zero.

**Matrices** (Muon). Each is updated as one 2-d matrix G (its gradient) of shape rows x cols:

- `patch_embed.weight` as an n x 48 matrix (output channel x (input channel, kernel row, kernel column) flattened);
- `cls_token` as an n x 1 matrix (a single column);
- `pos_embed` as a 5 x n matrix (position x feature; the update below gives the same result for its transpose);
- `blocks.*.attn.qkv.weight` as ONE 3n x n matrix (the q, k and v rows orthogonalised together, as stored);
- `blocks.*.attn.proj.weight` (n x n), `blocks.*.mlp.fc1.weight` (4n x n), `blocks.*.mlp.fc2.weight` (n x 4n),
  `head.weight` (10 x n).

With fixed momentum mu = 0.95 and the fixed coefficients (a, b, c) = (3.4445, -4.7750, 2.0315):

    B <- mu B + G                     (heavy-ball buffer, same shape as G)
    M = G + mu B                      (Nesterov form)
    X = M / (||M||_F + eps)           (Frobenius norm; eps is this group's eps)
    if rows > cols: X <- X^T
    repeat 5 times:
        A = X X^T
        X <- a X + (b A + c A A) X
    if rows > cols: X <- X^T
    U = X

(No other factor: U is used as it comes out of the iteration, for every shape.) The iteration maps each singular
value s of X (in [0, 1] after the division) through the same odd polynomial p(s) = a s + b s^3 + c s^5 applied five
times, leaving the singular vectors unchanged: singular values that start not too small end near 1 (within about
[0.68, 1.21]); much smaller ones are multiplied by roughly a^5 ~ 485. For the n x 1 `cls_token` this is p^5(s) times
M / ||M||_F with s = ||M||_F / (||M||_F + eps).

**Every other parameter** (biases, LayerNorm gains and biases, the LayerScale vectors) takes AdamW with betas fixed at
(0.9, 0.95):

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    U = (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

**Given premises on the matrix updates (facts of this task, not something to derive).** For each matrix above:

- Rank and spectrum: the momentum matrix M (which accumulates many steps' gradients) has rank equal to its smaller
  side for the hidden matrices (`qkv`, `proj`, `fc1`, `fc2`), and in general as many nonzero singular values as the
  matrix's fixed side, the token uses per step and the momentum history allow; its nonzero singular values are
  comparable to one another (its Frobenius norm is spread evenly over them).
- Saturation: a fixed fraction of those singular values start at s / (||M||_F + eps) >= 1/500, so after the five
  iterations the update U has that many singular values of order one (the polynomial's band above).
- Damping: eps never dominates: ||M||_F / (||M||_F + eps) stays bounded below by a positive constant.
- Input capture: the update's row space captures a fixed fraction (not shrinking with width) of the energy of the
  layer's input, so the update acts on the layer's inputs with its full singular values.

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
