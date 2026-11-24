## Case: class-conditional Diffusion Transformer (DiT) with adaLN-Zero, trained with AdEMAMix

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

AdEMAMix (Adam with an additional slow momentum added to the numerator), one parameter group per parameter tensor,
each with its own `lr`, `eps`, `weight_decay`, `beta1` and `beta2`. Per step t, for each parameter P with gradient g:

    m1 <- beta1 m1 + (1 - beta1) g          (fast momentum, bias-corrected below)
    m2 <- beta3 m2 + (1 - beta3) g          (slow momentum, not bias-corrected)
    v  <- beta2 v  + (1 - beta2) g^2
    P  <- P * (1 - lr * wd) - lr * (m1 / (1 - beta1^t) + alpha * m2) / (sqrt(v / (1 - beta2^t)) + eps)

with all states starting at zero, alpha = 5 fixed, and beta3 tied to beta1 by 1 - beta3 = (1 - beta1) / 1000 (so the
slow momentum always remembers 1000 times longer than the fast one; beta3 = 0.9999 at the base beta1 = 0.9). There is
no warmup schedule for alpha or beta3. Base betas: beta1 = 0.9, beta2 = 0.999. `pos_embed` is not trained
(requires_grad=False) and has no optimizer settings.

### Axes

The model is built as `Model(width=n, depth=L)` (heads = 2, the default).

- `width` (n): the hidden size, with the number of attention heads fixed at 2, so the head dimension is n / 2
  (attention uses softmax(q k^T / sqrt(head_dim)), as written in the source). Grows: the patch-embedding output
  channels, the position table's feature size, the timestep MLP's output and hidden size, the class-table rows' size,
  the stream, the q / k / v / output projections, the MLP (hidden 4n), and the modulation linears (inputs n, outputs
  6n per block and 2n in the final layer).
- `depth` (L): the number of DiT blocks.
- `batch` (B): the number of training examples (noised latents, each with its timestep and label) per step.
- `duration` (D): the total number of training examples processed in the run, D = B x (number of steps); the
  number of steps is D / B.
- Fixed: latent 4 x 8 x 8, patch 2 (16 tokens per example), 10 classes, sinusoidal timestep feature size 32, MLP
  ratio 4, output 16 values per patch, 2 heads.
- Base sizes (where the user tunes): width 32, depth 1, and the base batch size and run length. The training step's
  shape traced: a batch of 2 latents (2 x 4 x 8 x 8) with 2 timesteps and 2 labels, i.e. 32 tokens per step.

### Knobs

None. The source has no rescalable scalar constant: the attention scale is fixed at 1 / sqrt(head_dim), the residual
branches are added through the learned gates only, and the "1 +" of the modulation is fixed; everything must be done
through init std, lr, eps, wd and the betas.

### Training regime

Given facts of the task (assume them; they are not to be derived):

- Every parameter is used by every training example (no routing): each sees all B examples of a step and all D
  examples of the run.
- Noise-dominated training at both ends: on the base run and on every transferred run (any B, D, width, depth), the
  batch size stays below the critical batch size, i.e. per-step gradient noise dominates the mean gradient. The
  per-example gradient noise is fixed, the noise of a step's mean gradient scales as B^(-1/2), and the runs compared
  lie on the family where the mean gradient scales as D^(-1/2) (at the base point mean / noise = 1/2 per example).
  Each parameter's total movement over the run is held fixed (Theta(1)) as B and D change.
- Every momentum and second-moment average is on the "slow" memory class: its memory, counted in steps, is a fixed
  fraction of the run's number of steps (this holds for beta1 and beta2, and for beta3 through its tie to beta1).
- Duration exponent: at fixed batch size, the tuned learning rate of every parameter scales with the run length as
  D^(-1/2).
- Weight decay is the coefficient wd of the per-step factor (1 - lr * wd) shown above.

Coefficients of the case, in addition to init std / lr / eps / wd: `one_minus_beta1` (1 - beta1) and
`one_minus_beta2` (1 - beta2) for every trained parameter, as functions of width, depth, B and D (beta3 follows
beta1 by its fixed tie).

### Parameters

(n = width.)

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
