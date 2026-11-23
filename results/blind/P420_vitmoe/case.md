## Case: Vision Transformer with a mixture-of-experts MLP (V-MoE style)

A ViT classifier: a strided convolution embeds 4x4 patches, a learned class token is prepended, a learned position
embedding is added, then L pre-LayerNorm blocks (multi-head self-attention, then a mixture-of-experts MLP, each on a
residual branch), a final LayerNorm, and a linear head on the class token's output. In every block the MLP is a
mixture of experts: a bias-free linear router gives each token N logits, a softmax over all N experts is taken, the
top k = 2 experts are selected, their two probabilities are renormalised to sum to one (equivalently, a softmax over the
two selected logits), and the token's output is the weighted sum of the two selected experts' outputs. Each expert is a
bias-free two-layer GELU MLP (width -> 2 x width -> width). The experts' matrices are stored stacked, one tensor per
layer type with the expert index first. There is no capacity limit (no tokens are dropped) and no auxiliary loss.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

(For the stacked expert tensors the update is entrywise as written: one tensor, one lr / eps / wd for all experts.)

### Axes

- `width` (n): the hidden size. Grows: the residual stream, the patch-embedding output channels, the class token and
  position embedding's feature size, q / k / v / output projections, each expert's hidden size (2n), the router's input.
  The number of attention heads stays fixed at 2, so the head dimension is n / 2 (attention uses the standard
  softmax(q k^T / sqrt(head_dim)) scaling, as written in the source).
- `depth` (L): the number of blocks.
- `experts` (N): the number of experts per block. Grows: the router's output size and the leading (expert) dimension
  of the stacked expert tensors. Fixed: top-k = 2 selected per token, each expert's size. Routing is taken to be
  balanced: each expert receives on average a k / N share of the batch's token slots per step (B x T x k / N of them).
- Fixed: image size 8 x 8, 3 channels, patch size 4 (4 patches + 1 class token = 5 tokens), 10 classes, batch size,
  number of training steps.
- Base sizes (where the user tunes): width 32, depth 1, experts 4. Training step shape: a batch of 2 images
  (2 x 3 x 8 x 8), i.e. 10 tokens and 20 expert slots per block per step.

### Knobs

None. The source has no rescalable scalar constant: the attention scale is fixed at 1 / sqrt(head_dim) and the
residual branches are added unscaled; everything must be done through init std, lr, eps and wd.

### Parameters

- `patch.weight`: patch-embedding convolution kernel, n x 3 x 4 x 4; `patch.bias`: n.
- `cls_token`: class token, 1 x 1 x n.
- `pos_embed`: position embedding, 1 x 5 x n.
- `blocks.*.ln1.weight`, `blocks.*.ln1.bias`: pre-attention LayerNorm gain and bias, n each.
- `blocks.*.attn.q.weight`, `blocks.*.attn.k.weight`, `blocks.*.attn.v.weight`: query / key / value projections,
  n x n each; `blocks.*.attn.q.bias`, `blocks.*.attn.k.bias`, `blocks.*.attn.v.bias`: n each.
- `blocks.*.attn.proj.weight`: attention output projection, n x n; `blocks.*.attn.proj.bias`: n.
- `blocks.*.ln2.weight`, `blocks.*.ln2.bias`: pre-MoE LayerNorm gain and bias, n each.
- `blocks.*.moe.router.weight`: router, N x n.
- `blocks.*.moe.up`: stacked expert input matrices, N x 2n x n (expert e's matrix is `up[e]`, 2n x n).
- `blocks.*.moe.down`: stacked expert output matrices, N x n x 2n (expert e's matrix is `down[e]`, n x 2n).
- `ln_f.weight`, `ln_f.bias`: final LayerNorm gain and bias, n each.
- `head.weight`: classification head, 10 x n; `head.bias`: 10.
