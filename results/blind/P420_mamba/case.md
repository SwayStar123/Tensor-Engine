## Case: a Mamba (selective state-space) language model

`Model(width, depth)` in model.py: token embedding, `depth` pre-norm residual blocks `h <- h + Mixer(RMSNorm(h))`, a
final RMSNorm and an untied linear head to the 16-token vocabulary. Each mixer:

- `in_proj` maps the width-n stream to 4n features, split into the scan input x (2n) and the gate z (2n);
- a depthwise causal convolution of x along the sequence (kernel 4, one weight row of 4 taps and a bias per
  channel; written as left zero-padding, windows of 4 positions and a weighted sum), then SiLU;
- the selective scan: a step size Δ = softplus(s) with s = `dt_proj(dt_in(x))` (a low-rank projection through
  n/16 features, with a bias), input-dependent B = `B_proj(x)` and C = `C_proj(x)` (4 state features each). Per channel
  c and state k, h_t = exp(-Δ_t) h_{t-1} + Δ_t B_t x_t, i.e. the zero-order-hold discretisation with the state
  matrix fixed at A = -1 (the code writes exp(-softplus(s)) as the identical sigmoid(-s)); the recurrence runs as an
  explicit loop over the 6 positions; y_t = Σ_k C_t,k h_t,k + D x_t with a learned per-channel D;
- y is gated by SiLU(z) and mapped back to width n by `out_proj`.

### Optimizer

`torch.optim.AdamW` with one parameter group per tensor. Each group has its own learning rate `lr`, epsilon `eps`
and decoupled weight decay `weight_decay` (update `P <- P * (1 - lr * wd)` then the Adam step
`P <- P - lr * m_hat / (sqrt(v_hat) + eps)`). The betas are fixed (e.g. 0.9, 0.95) and the same for every group.
The loss is the next-token cross-entropy averaged over the batch and the positions.

### Axes

- **width** n (base 32): the model width; the expanded channel count 2n and the step-size rank n/16 grow with it.
  Fixed: state size 4, convolution kernel 4, expansion factor 2, vocabulary 16, sequence length 6.
- **depth** L (base 1): the number of residual blocks; each block's parameters are separate.

One training step sees a batch of 2 sequences x 6 tokens; batch size, sequence length and step count stay fixed.

### Knobs

None: the source has no scalar multiplier to rescale. Every parameter keeps the source's forward pass; only its init
std, lr, eps and weight decay change.

### Parameters

- `embedding.weight`: 16 x n (vocabulary x width), init normal std 1.
- `blocks.*.norm.weight`: n, RMSNorm gain, init 1.
- `blocks.*.mixer.in_proj.weight`: 4n x n.
- `blocks.*.mixer.conv_weight`: 2n x 4 (the 4 taps of each channel's causal convolution).
- `blocks.*.mixer.conv_bias`: 2n, init 0.
- `blocks.*.mixer.dt_in.weight`: (n/16) x 2n.
- `blocks.*.mixer.dt_proj.weight`: 2n x (n/16).
- `blocks.*.mixer.dt_proj.bias`: 2n, init softplus^-1 of a log-uniform value in [0.001, 0.1].
- `blocks.*.mixer.B_proj.weight`: 4 x 2n.
- `blocks.*.mixer.C_proj.weight`: 4 x 2n.
- `blocks.*.mixer.D`: 2n, init 1.
- `blocks.*.mixer.out_proj.weight`: n x 2n.
- `norm_f.weight`: n, init 1.
- `head.weight`: 16 x n.

Matrices start normal with std fan_in^-1/2 (fan_in = the input features; 4 for `conv_weight`), as in the source.
