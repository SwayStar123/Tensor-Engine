## Case: diffusion U-Net (DDPM / improved-DDPM style noise predictor)

A U-Net that predicts the noise added to an image, given the noisy image and the integer diffusion timestep. The
timestep t is turned into n sinusoidal features (n/2 cosines and n/2 sines of t times fixed frequencies
10000^(-i/(n/2))), then a two-layer MLP (linear n -> 4n, SiLU, linear 4n -> 4n) gives the time embedding. A 3x3
convolution lifts the image to n channels. There are two resolution levels (8 x 8 with n channels, 4 x 4 with 2n
channels). A ResBlock is: GroupNorm -> SiLU -> 3x3 conv, then a second GroupNorm whose output is modulated by the time
embedding (a linear map of SiLU(time embedding) gives a per-channel scale s and shift b: h <- GroupNorm(h) * (1 + s) + b),
then SiLU -> 3x3 conv, added to the block input (through a 1x1 conv when the channel count changes). Down path: at each
level a sequence of ResBlocks (at the 4 x 4 level each ResBlock is followed by a self-attention block), the level's
output is kept as a skip, then a stride-2 3x3 conv halves the resolution and doubles the channels (n -> 2n). Middle (at
4 x 4): ResBlock, self-attention, ResBlock. Up path, lowest level first: the input is concatenated with that level's
skip along channels, a "merge" ResBlock maps the concatenation back to the level's channel count, then a sequence of
ResBlocks (with self-attention after each at 4 x 4), then (from 4 x 4 to 8 x 8) nearest-neighbour upsampling by 2 and a
3x3 conv (2n -> n). Output: GroupNorm -> SiLU -> 3x3 conv to 3 channels. The self-attention block is: GroupNorm, the 16
pixels as tokens, multi-head attention with separate q / k / v linear projections (with biases), the standard
softmax(q k^T / sqrt(head_dim)) v, an output projection, added to the block input. The last conv of every ResBlock, the
output projection of every attention block, and the final output conv are zero-initialised (as in DDPM). Every
GroupNorm has 8 groups and an affine gain and bias. The loss is the mean squared error between the model's output
and the noise. The source follows below this description.

### Optimizer

Adafactor with a factored second moment, first-moment momentum and update clipping, at an absolute step size. Per
parameter group (one group per parameter tensor) the hyperparameters are **lr**, **eps** and **wd** (decoupled decay);
betas are fixed at (beta1, beta2) = (0.9, 0.99) and the clipping threshold at d = 1. Weight decay is decoupled and
applied before the step, `P <- P * (1 - lr * wd)`, then `P <- P - lr * U` with U the update below. Step t = 1, 2, ...;
all states start at zero.

For a matrix parameter with gradient G (rows x cols; the rule is symmetric under transposition):

    S = G * G + eps                                    (eps added to every squared entry: Adafactor's eps1)
    m <- beta1 m + (1 - beta1) G
    r <- beta2 r + (1 - beta2) S 1                     (row sums, length rows)
    c <- beta2 c + (1 - beta2) 1^T S                   (column sums, length cols)
    V = r c^T / sum(r)
    U = (m / (1 - beta1^t)) / sqrt(V / (1 - beta2^t))  (entrywise)
    U <- U / max(1, RMS(U) / d)                        (RMS over all entries of U)

A convolution kernel (out, in, k, k) is treated as the matrix out x (in * k * k): rows are output channels, columns
are input channel and kernel position together. A vector parameter (biases, GroupNorm gains and biases) runs the same
rule as a 1 x n matrix, so V reduces to the per-entry EMA of g^2 + eps and the clip uses the vector's RMS.

What this variant is not: no relative step size (the lr is not multiplied by RMS(P) and has no time schedule), no
second eps (eps2), no decaying beta2 schedule (beta2 is the constant above, with bias correction), and the
momentum is applied before the normalisation (the clip acts on m_hat / sqrt(V_hat)).

### Axes

- `width` (n): the base channel count. Grows: the channels of every level (n at 8 x 8, 2n at 4 x 4), the sinusoidal
  timestep feature count (n), the time-embedding size (4n), every ResBlock's and attention block's channels, the
  FiLM linears' outputs (2 x the block's channels). Fixed: 8 GroupNorm groups everywhere (channels per group grow),
  2 attention heads (the head dimension is 2n / 2 = n and grows), 2 resolution levels, kernel sizes.
- `depth` (L): the number of ResBlocks in each of the four repeated sequences (`down.0.blocks`, `down.1.blocks`,
  `up.0.blocks`, `up.1.blocks`; at the 4 x 4 level each element is a ResBlock followed by an attention block). The
  merge ResBlocks, the middle blocks, the down / up sampling convs, the time MLP, the input and output convs do not
  repeat: there is one of each at every depth.
- Fixed along both axes: image 8 x 8 with 3 channels, timesteps in [0, 1000), batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 4 noisy images (4 x 3 x 8 x 8)
  with their 4 integer timesteps; the loss averages the squared error over all 4 x 3 x 8 x 8 output entries.

### Knobs

None. Every scalar constant of the source keeps exactly the value the source computes at every size (the attention
scale 1 / sqrt(head_dim), the 1 in (1 + s), the GroupNorm eps, the sinusoid's period 10000), and residual additions
are unscaled. `_normal`'s std (1 / sqrt(fan_in)) and the zero / one inits are only the base inits: each parameter's
init std, lr, eps and weight decay may scale (a zero init stays zero).

### Parameters

n = width; "k x k" conv kernels are stored (out, in, k, k). Every `.bias` below is a vector of the layer's output size,
zero-initialised; every GroupNorm `.weight` (gain) is initialised to 1 and `.bias` to 0.

- `time_in.weight`: 4n x n; `time_in.bias`. `time_out.weight`: 4n x 4n; `time_out.bias`.
- `conv_in.weight`: n x 3 x 3 x 3; `conv_in.bias`.
- `down.0.blocks.*` (ResBlocks at n channels, 8 x 8): `norm1.weight`, `norm1.bias` (n); `conv1.weight` n x n x 3 x 3,
  `conv1.bias`; `emb.weight` 2n x 4n (FiLM scale and shift), `emb.bias`; `norm2.weight`, `norm2.bias` (n);
  `conv2.weight` n x n x 3 x 3 (zero init), `conv2.bias`.
- `down.0.downsample.conv.weight`: 2n x n x 3 x 3 (stride 2); `down.0.downsample.conv.bias`.
- `down.1.blocks.*.res.*` (ResBlocks at 2n channels, 4 x 4): `norm1` (2n), `conv1.weight` 2n x 2n x 3 x 3, `emb.weight`
  4n x 4n, `norm2` (2n), `conv2.weight` 2n x 2n x 3 x 3 (zero init), with their biases.
- `down.1.blocks.*.attn.*` (attention at 2n channels): `norm.weight`, `norm.bias` (2n); `q.weight`, `k.weight`,
  `v.weight`: 2n x 2n each, with `q.bias`, `k.bias`, `v.bias`; `proj_out.weight` 2n x 2n (zero init), `proj_out.bias`.
- `mid_res1.*`, `mid_res2.*`: ResBlocks at 2n channels (shapes as `down.1.blocks.*.res.*`). `mid_attn.*`: attention at
  2n channels (shapes as `down.1.blocks.*.attn.*`).
- `up.0.merge.*` (4 x 4 level, input 2n + 2n skip channels -> 2n): `norm1` (4n), `conv1.weight` 2n x 4n x 3 x 3,
  `emb.weight` 4n x 4n, `norm2` (2n), `conv2.weight` 2n x 2n x 3 x 3 (zero init), `skip.weight` 2n x 4n x 1 x 1, with
  their biases.
- `up.0.blocks.*.res.*`, `up.0.blocks.*.attn.*`: as `down.1.blocks.*.res.*` / `.attn.*`.
- `up.0.upsample.conv.weight`: n x 2n x 3 x 3; `up.0.upsample.conv.bias`.
- `up.1.merge.*` (8 x 8 level, input n + n skip channels -> n): `norm1` (2n), `conv1.weight` n x 2n x 3 x 3,
  `emb.weight` 2n x 4n, `norm2` (n), `conv2.weight` n x n x 3 x 3 (zero init), `skip.weight` n x 2n x 1 x 1, with their
  biases.
- `up.1.blocks.*`: as `down.0.blocks.*`.
- `out_norm.weight`, `out_norm.bias` (n); `out.weight` 3 x n x 3 x 3 (zero init); `out.bias` (3).
