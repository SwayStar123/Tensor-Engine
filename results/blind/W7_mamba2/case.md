## Case: Mamba-2 (state-space duality) sequence regressor

A sequence-to-sequence regressor built from Mamba-2 blocks. Each example is a sequence of 8 positions with 3 continuous
input features; a linear encoder (with bias) maps each position to the residual stream of width n, then L pre-norm
residual blocks follow (h <- h + Mixer(RMSNorm(h))), then a final RMSNorm and a linear head (with bias) giving 2
regression targets per position. The loss is the mean squared error over every target of every position.

Each block's mixer (Mamba-2 / SSD, single group of B and C, state size N = 8):
- From the normed input u, five bias-free linear maps give z (2n channels), x (2n channels), B (N), C (N) and the
  per-head step logits (H = 2n / 16 heads, head size P = 16).
- x, B and C each go through their own depthwise causal convolution of kernel 4 (per channel: 4 taps and a bias,
  zero history before the first position), then SiLU.
- dt = sigmoid(step logits + dt_bias) per head; A = -exp(A_log) per head (a scalar per head).
- The state-space recurrence, per head h, per channel p of that head and per state index s, over positions t:
  state_t = exp(dt_t A) state_{t-1} + dt_t x_t B_t (state starts at zero), y_t = sum_s C_t[s] state_t[s].
  The decay exp(dt_t A) and the step dt_t are shared by the 16 channels of a head; B_t and C_t are shared by all
  channels. In the source the recurrence is written with each head's dt and decay copied to its 16 channels.
- Skip: y += D * x with one D per channel (2n of them).
- Gated output norm: RMSNorm(y * SiLU(z)) with a learned gain (2n), then a bias-free out_proj back to width n.

### Optimizer

`torch.optim.AdamW` with one parameter group per parameter tensor, each with its own `lr`, `eps` and `weight_decay`;
betas fixed at (0.9, 0.999). Per step, for each parameter P with gradient g:

    m <- beta1 m + (1 - beta1) g;   v <- beta2 v + (1 - beta2) g^2
    P <- P * (1 - lr * wd) - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)

### Axes

- `width` (n): the residual stream width. Grows: the stream, the encoder's output, the inner width 2n (z, x, the
  convolution of x, D, the gated norm, out_proj's input), and the number of heads H = 2n / 16 (dt_proj's output,
  dt_bias, A_log). Fixed: the head size 16, the state size N = 8 (B_proj, C_proj, their convolutions), the kernel
  size 4, the 3 input features, the 2 targets.
- `depth` (L): the number of residual blocks.
- Fixed: sequence length 8, batch size, number of training steps.
- Base sizes (where the user tunes): width 32, depth 1. Training step shape: a batch of 2 sequences of 8 positions
  (input 2 x 8 x 3), i.e. 16 positions per step.

### Knobs

None. The source has no rescalable scalar constant: the residual branches are added unscaled, A_INIT, DT_MIN / DT_MAX
and the norm eps are fixed; everything must be done through init std, lr, eps and wd.

### Parameters

- `encoder.weight`: n x 3; `encoder.bias`: n.
- `blocks.*.norm.weight`: pre-mixer RMSNorm gain, n.
- `blocks.*.mixer.z_proj.weight`: gate projection, 2n x n.
- `blocks.*.mixer.x_proj.weight`: input projection, 2n x n.
- `blocks.*.mixer.B_proj.weight`, `blocks.*.mixer.C_proj.weight`: state input / output projections, 8 x n each.
- `blocks.*.mixer.dt_proj.weight`: step projection, H x n (H = 2n / 16).
- `blocks.*.mixer.conv_x.weight`: depthwise causal convolution taps for x, 2n x 4; `blocks.*.mixer.conv_x.bias`: 2n.
- `blocks.*.mixer.conv_B.weight`, `blocks.*.mixer.conv_C.weight`: taps for B and C, 8 x 4 each;
  `blocks.*.mixer.conv_B.bias`, `blocks.*.mixer.conv_C.bias`: 8 each.
- `blocks.*.mixer.dt_bias`: per-head step bias, H (initialised so that dt starts log-uniform in [0.001, 0.1]).
- `blocks.*.mixer.A_log`: per-head log decay rate, H (initialised to log 4 in every head).
- `blocks.*.mixer.D`: per-channel skip, 2n (initialised to 1).
- `blocks.*.mixer.norm.weight`: gated output RMSNorm gain, 2n.
- `blocks.*.mixer.out_proj.weight`: output projection, n x 2n.
- `norm_f.weight`: final RMSNorm gain, n.
- `head.weight`: 2 x n; `head.bias`: 2.
