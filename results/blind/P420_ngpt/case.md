## Case: normalised-stream transformer

The model keeps its hidden state at unit RMS: every block reads the stream directly (no pre-norm), normalises each
sub-layer's output, and moves the stream towards it by a learned per-coordinate step,
`h <- Norm(h + alpha * (Norm(branch) - h))`, where `Norm(x) = x / sqrt(mean(x^2) + 1e-12)` over the model dimension.
Queries and keys are RMS-normalised per head and multiplied by learned gains; attention is non-causal over the `SEQ`
positions; the MLP is `down(gelu(up(h)))`; there is no final norm; the logits are multiplied by a learned
per-class gain. Several learned vectors are stored reparameterised: the forward pass uses
`param * (X_INIT / X_SCALE)` while `param` itself is initialised to the constant `X_SCALE` (so the effective value
starts at `X_INIT`).

### Optimizer

Adam on every parameter (torch.optim.Adam semantics: `m <- b1 m + (1 - b1) g`, `v <- b2 v + (1 - b2) g^2`,
bias-corrected `m_hat = m / (1 - b1^t)`, `v_hat = v / (1 - b2^t)`, step `P <- P - lr * m_hat / (sqrt(v_hat) + eps)`),
fixed betas (0.9, 0.99), with per-parameter `lr`, `eps` and decoupled weight decay `wd` (`P <- P * (1 - lr * wd)`
before the step, as AdamW). The matrices differ in one way:

- **Weight matrices** (`embed.weight`, `head.weight`, and in every block `q`, `k`, `v`, `o`, `up`, `down`): after
  every Adam step (taken on the stored matrix, with no tangent projection), each vector of the matrix along the
  model dimension is rescaled back to the Euclidean norm it had at initialisation:
  `w_i <- r_i * w_i / ||w_i||`, where `r_i = ||w_i||` at step 0 and the `w_i` are:
  - rows of the torch weight (`W[i, :]`) for `q`, `k`, `v`, `up` and `head` (their input is the model dimension),
  - columns of the torch weight (`W[:, j]`) for `o` and `down` (their output is the model dimension),
  - rows of `embed.weight` (one vector per token).

  Their init std therefore also fixes their norm for the whole run. They have no weight decay (the fixed norm
  replaces it): answer `"n/a"` for their `wd`. They do have `lr` and `eps`.
- **Vectors** (`s_q`, `s_k`, `alpha_attn`, `alpha_mlp`, `s_z`): plain Adam as above, no norm constraint; they have
  `lr`, `eps` and `wd`.

### Axes

- `width` (base 32): the model dimension `width`. The head count stays fixed at `HEADS = 2`, so the head dimension
  `width / HEADS` grows; the MLP hidden size is `4 * width`.
- `depth` (base 1): the number of blocks.

Fixed: vocabulary (`VOCAB = 64`, also the class count of the output), sequence length `SEQ = 8`, batch size
`BATCH = 4`; one training step sees a `BATCH x SEQ` batch of token ids (cross-entropy loss on the logits).

### Knobs

Named module-level scalars of model.py that may be rescaled (give each one's width and depth exponents):

- `ALPHA_INIT`, `ALPHA_SCALE`: the reparameterisation constants of both per-block steps `alpha_attn`, `alpha_mlp`
  (effective step `alpha_* * (ALPHA_INIT / ALPHA_SCALE)`, stored init `ALPHA_SCALE`).
- `SQK_INIT`, `SQK_SCALE`: the same for the query and key gains `s_q`, `s_k`.
- `SZ_INIT`, `SZ_SCALE`: the same for the logit gain `s_z`.
- `SCORE_SCALE`: the constant multiplying the attention scores `q . k` (base value 0.25).

For the reparameterised vectors, their `init_std` is `"const"` (they start at the constant `X_SCALE`, whose scaling
is the knob's); their `lr`, `eps` and `wd` refer to the stored parameter.

### Parameters

- `embed.weight`: `VOCAB x width` token embedding, init N(0, 0.02^2).
- `blocks.*.q.weight`, `blocks.*.k.weight`, `blocks.*.v.weight`, `blocks.*.o.weight`: `width x width`, init
  N(0, 0.02^2).
- `blocks.*.s_q`, `blocks.*.s_k`: `width / HEADS` (shared by both heads), init constant `SQK_SCALE`.
- `blocks.*.alpha_attn`, `blocks.*.alpha_mlp`: `width`, init constant `ALPHA_SCALE`.
- `blocks.*.up.weight`: `4 width x width`; `blocks.*.down.weight`: `width x 4 width`; init N(0, 0.02^2).
- `head.weight`: `VOCAB x width`, init N(0, 0.02^2).
- `s_z`: `VOCAB`, init constant `SZ_SCALE`.
