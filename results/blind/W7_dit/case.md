## Case: class-conditional Diffusion Transformer (DiT) with adaLN-Zero

A DiT noise-prediction network on latent images. A strided convolution embeds 2 x 2 patches of the 4-channel 8 x 8
latent (16 tokens), and a fixed (not trained) 2-D sine-cosine position table is added. The conditioning vector c is the
sum of a timestep embedding (fixed sinusoidal features of the integer timestep, size 32, then Linear -> SiLU -> Linear)
and a class embedding (a learned table, one row per class). Then L blocks, each: c -> SiLU -> a linear layer giving six
per-example vectors (shift, scale and gate for the attention branch, and the same three for the MLP branch); the
stream x is updated as

    x <- x + gate_msa * Attention(LayerNorm(x) * (1 + scale_msa) + shift_msa)
    x <- x + gate_mlp * MLP(LayerNorm(x) * (1 + scale_mlp) + shift_mlp)

with LayerNorms that have no learnable gain or bias, multi-head self-attention (one fused q / k / v projection with
bias, softmax(q k^T / sqrt(head_dim)) v per head, an output projection with bias) and a GELU (tanh form) MLP of
hidden size 4 x width. A final layer applies the same modulation with its own shift and scale from c (a linear layer
on SiLU(c)), then a linear layer to the 2 x 2 x 4 = 16 noise values of each patch. The modulation linears of every
block and of the final layer, and the final linear, are initialised to exactly zero (weights and biases), so at
initialisation every residual branch is gated off and the output is zero ("adaLN-Zero"). The loss is the mean squared
error between the output and the noise that was added to the latent, in the same per-patch layout (`patchify`).

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

`pos_embed` is not trained (requires_grad=False) and has no optimizer settings.

### Axes

The model is built as `Model(width=h * H, depth=L, heads=H)`: width n = H x h, head dimension h = n / H.

- `head_dim` (h): the size of each attention head, with the number of heads fixed at 2; the width n = 2h grows with it.
- `heads` (H): the number of attention heads, with the head size fixed at 16; the width n = 16 H grows with it.
- `depth` (L): the number of DiT blocks.
- Everything that is a width-n dimension grows with n under either axis: the patch-embedding output channels, the
  position table's feature size, the timestep MLP's output and hidden size, the class-table rows' size, the stream,
  the q / k / v / output projections, the MLP (hidden 4n), and the modulation linears (inputs n, outputs 6n per block
  and 2n in the final layer).
- Fixed: latent 4 x 8 x 8, patch 2 (16 tokens), 10 classes, sinusoidal timestep feature size 32, MLP ratio 4, output
  16 values per patch, batch size, number of training steps.
- Base sizes (where the user tunes): head_dim 16, heads 2 (width 32), depth 1. Training step shape: a batch of 2
  latents (2 x 4 x 8 x 8) with 2 timesteps and 2 labels, i.e. 32 tokens per step.

### Knobs

None. The source has no rescalable scalar constant: the attention scale is fixed at 1 / sqrt(head_dim), the residual
branches are added through the learned gates only, and the "1 +" of the modulation is fixed; everything must be done
through init std, lr, eps and wd.

### Parameters

(n = width = H x h.)

- `x_embedder.weight`: patch-embedding convolution kernel, n x 4 x 2 x 2; `x_embedder.bias`: n.
- `pos_embed`: fixed sine-cosine position table, 1 x 16 x n (not trained).
- `t_embedder.mlp.0.weight`: timestep MLP input layer, n x 32; `t_embedder.mlp.0.bias`: n.
- `t_embedder.mlp.2.weight`: timestep MLP output layer, n x n; `t_embedder.mlp.2.bias`: n.
- `y_embedder.weight`: class embedding table, 10 x n.
- `blocks.*.adaLN_modulation.1.weight`: the block's modulation linear, 6n x n (zero init); `blocks.*.adaLN_modulation.1.bias`: 6n (zero init).
- `blocks.*.attn.mha.in_proj_weight`: fused q / k / v projection, 3n x n; `blocks.*.attn.mha.in_proj_bias`: 3n.
- `blocks.*.attn.mha.out_proj.weight`: attention output projection, n x n; `blocks.*.attn.mha.out_proj.bias`: n.
- `blocks.*.mlp.fc1.weight`: MLP input layer, 4n x n; `blocks.*.mlp.fc1.bias`: 4n.
- `blocks.*.mlp.fc2.weight`: MLP output layer, n x 4n; `blocks.*.mlp.fc2.bias`: n.
- `final_layer.adaLN_modulation.1.weight`: the final layer's modulation linear, 2n x n (zero init);
  `final_layer.adaLN_modulation.1.bias`: 2n (zero init).
- `final_layer.linear.weight`: output layer, 16 x n (zero init); `final_layer.linear.bias`: 16 (zero init).
