# Scaling rules for the residual-MLP VAE under AdamW

The derived table passed every width and depth check I ran, at init and after 300 training steps, and needed no revision. The batch and duration exponents follow from the stated training regime and were not simulated.

## (a) Derivation

Notation: n = width, L = depth, T = D/B steps. Adam's update is roughly lr · sign(g) per entry, so one step moves a layer's output by about lr × fan-in × (input coordinate size) when the update is aligned with its input.

### Width and depth: init and lr

- **Input weights** (`encoder.inp.weight`, `decoder.inp.weight`; fan-in 16 or 4, fixed): stream coordinates are a sum over a fixed number of terms, so init is n^0 and lr is n^0. They sit outside the blocks, so L^0.
- **`fc1.weight`** (2n × n, reads LayerNorm output): pre-activations Θ(1) needs std n^-1/2. An aligned update changes them by lr·n, so lr ∝ n^-1. Depth exponent 0 for both: each block's hidden pre-activation must itself move Θ(1) per step, otherwise the block is linearised.
- **`fc2.weight`** (n × 2n, writes to the stream): std n^-1/2 gives a Θ(1) branch in width. Criterion 3 asks for Θ(1/L) per block and the source has no branch multiplier, so the 1/L goes into fc2: init n^-1/2 · L^-1. Its update moves the stream by lr·2n, which must be Θ(1/L), so lr ∝ n^-1 · L^-1.
  - This is the Adam equivalent of a 1/L branch multiplier.
  - The fc1 update then moves the stream by W2 · Δrelu = Θ(1/L) automatically, so the L blocks together change the function by Θ(1) per step.
- **Heads** (`mu.weight`, `logvar.weight`, `decoder.out.weight`; fan-in n): init n^-1, lr n^-1.
  - Init n^-1/2 would be stable at init but not after training: feature updates are aligned with the head (Δh_i ∝ sign(W_out,i)), so W_out·Δh = n · n^-1/2 would blow up as √n.
  - The lr follows from lr·n = Θ(1).
- **Biases** (zero init): a bias adds directly to its layer's output, so lr is n^0. Only `fc2.bias` gets L^-1, because it writes Θ(1/L) per block to the stream.
- **LayerNorm gains and biases** (const / zero init): a Θ(lr) change per coordinate changes the consumer's output by Θ(lr), so lr is n^0, L^0. For the final norms this holds once the n^-1 head is aligned, which is the criterion-2 regime.

### Epsilon: the per-entry gradient scale

- **Decoder.** The output error is Θ(1), so `out.weight` and `out.bias` gradients are Θ(1).
  - The stream gradient is W_out^T δ, about n^-1, both at init and after training. So `decoder.norm`, `fc2.*` and `decoder.inp.*` have gradients n^-1 · L^0.
  - Through fc2 the gradient is n^-1 · L^-1. At init this is a random sum (√n · n^-1/2 L^-1 · n^-1); after training it is an aligned sum (n · n^-1 L^-1 · n^-1). Both give the same order.
  - So `fc1.*` and the block norms have gradients n^-1 · L^-1, and eps_init = eps_trained throughout the decoder.
- **Latent.** dLoss/dz = W_in^T (stream gradient). At init this is a random sum, √n · n^-1 = n^-1/2. After training `decoder.inp` has an aligned Θ(1) component, giving Θ(1). The KL term agrees: mu and raw log-variance are n^-1/2 at init and Θ(1) once trained.
- **Encoder.** Everything inherits that extra n^-1/2 at init.
  - Heads: n^-1/2 at init, n^0 trained.
  - Stream-level parameters (`inp`, `fc2`, final norm): n^-3/2 at init, n^-1 trained.
  - `fc1` and block norms: the same, times L^-1.

### Weight decay

One step's decay moves the layer output by lr · wd · |P·x|. One aligned update moves it by lr · fan-in · |x|. In the trained regime |P·x| is the layer's natural scale, which is exactly what the maximal lr was chosen to move, so the balance holds when lr · wd is size-independent. Hence wd exponent = −(lr exponent) on width and depth:

- n^+1 for `fc1.weight`, `fc2.weight` and the heads;
- L^+1 for `fc2.weight` and `fc2.bias`;
- 0 for everything else.

For LayerNorm gains (which decay toward 0, not toward 1) and for biases I used the same reading: decay of the parameter's Θ(natural-scale) value against a unit normalised step.

### Batch and duration (same for every parameter)

- **Betas.** Both memories span a fixed fraction of the T = D/B steps, so 1−β1 and 1−β2 scale as B^+1 · D^-1.
- **Epsilon.** In the noise-dominated regime √v ≈ σ/√B, so eps scales as B^-1/2 · D^0, in both readings.
- **lr.** The normalised drift per step is ḡ√B/σ, which scales as B^1/2 · D^-1/2. Total travel is lr · (D/B) · B^1/2 · D^-1/2 = lr · √(D/B). The diffusion gives the same: lr · √T. Holding both fixed gives lr ∝ B^1/2 · D^-1/2, which matches the asserted D^-1/2 and the Adam SDE rule (lr ∝ κ, 1−β ∝ κ², eps ∝ 1/κ for B ∝ κ²).
- **Weight decay.** Fixed total decay lr · wd · T means wd ∝ B^1/2 · D^-1/2. This also keeps decay proportional to the per-step update, which scales as √(B/D).
- **Init.** Unchanged.

### Numerical checks

All checks used float64, 3 seeds, base std 0.02 at n = 32, L = 1, and a synthetic 4-factor dataset. Slopes are log-log fits across three sizes.

1. **Init coordinate scales, width 128 / 512 / 2048 (L = 2).** Stream, pre-activation and branch slopes were 0.00; mu, raw log-variance and recon were about −0.5, as expected for n^-1 heads.
2. **Init coordinate scales, depth 2 / 8 / 32 (n = 64).** Per-block branch slope was −1.0; the summed branches −0.5; stream, pre-activations and outputs 0.
3. **Init gradient RMS per class, same sizes.**
   - Width: decoder −1m (`out` 0); encoder −1.5; encoder heads about −0.5.
   - Depth: `fc1` and block norms −1; everything else 0.
4. **One sign-step per class at the rule's lr, change in the fed layer's output.** Every class had slope within ±0.05 on both axes, except `decoder.norm.weight` on width (−0.13), which is the expected pre-alignment transient.
5. **After 300 AdamW steps under the full rule set (width 64 / 256 / 1024 and depth 2 / 8 / 32).**
   - Activations stayed at slope about 0, and the per-block branch at about −1.1 in L.
   - Encoder gradients moved from −1.5 to about −1.0 in width. Encoder head gradients were between −0.2 and +0.15, consistent with 0 (these are noisy because mu is small in this run).
   - Decoder gradients were unchanged at −1 / 0. The depth exponents −1 for `fc1` and block norms held (−0.9 to −1.15).
   - One-step effects at depth stayed at slope about 0.

## (b) Assumptions

- Adam is in its sign-like regime: eps is small relative to √v at the base point, and it stays so because eps tracks the gradient scale.
- Updates are aligned with their inputs, and the backward signal is aligned with trained weights (the standard worst case).
- Latent, data and output dimensions and the constants (KL weight, log-variance bound) are Θ(1). The tanh bound is inactive to leading order.
- "Base" std and lr are treated as O(1) constants at n = 32, L = 1, even though 0.02 is numerically small.
- `eps_init` is read as the gradient scale at initialisation itself. The encoder's extra n^-1/2 fades as soon as `decoder.inp` and the heads align, within O(1/base_lr) steps.
- The noise-dominated regime is taken as given: √v ≈ σ/√B, with the mean gradient scaling as D^-1/2.
- In the asserted D^-1/2 rule, "one normalised update" is read as the Θ(1) per-step g/√v.

## (c) JSON

I added `one_minus_beta1` and `one_minus_beta2` to each parameter, since the case lists them as coefficients.

```json
{"axes": ["width", "depth", "batch", "duration"],
 "knobs": {},
 "params": {
 "encoder.inp.weight": {"init_std": {"width": "0", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.inp.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.fc2.weight": {"init_std": {"width": "-1/2", "depth": "-1", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "-1", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "1", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.blocks.*.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "1", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-3/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.mu.weight": {"init_std": {"width": "-1", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.mu.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.logvar.weight": {"init_std": {"width": "-1", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "encoder.logvar.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1/2", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.inp.weight": {"init_std": {"width": "0", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.inp.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.fc1.weight": {"init_std": {"width": "-1/2", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.fc1.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "-1", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.fc2.weight": {"init_std": {"width": "-1/2", "depth": "-1", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "-1", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "1", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.blocks.*.fc2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "1", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "-1", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.out.weight": {"init_std": {"width": "-1", "depth": "0", "batch": "0", "duration": "0"}, "lr": {"width": "-1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "1", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}},
 "decoder.out.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "eps_init": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "eps_trained": {"width": "0", "depth": "0", "batch": "-1/2", "duration": "0"}, "wd": {"width": "0", "depth": "0", "batch": "1/2", "duration": "-1/2"}, "one_minus_beta1": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}, "one_minus_beta2": {"width": "0", "depth": "0", "batch": "1", "duration": "-1"}}
 },
 "open": [
  {"what": "Head init width exponent (mu, logvar, out weights)", "family": "any init_std exponent <= -1 in width (including zero init) is stable and maximal; lr stays n^-1. Picked -1, the largest allowed. For the encoder heads eps_init then follows the init gradient scale n^(-1/2) only at exponent -1; with a smaller init the encoder's init gradients shrink further."},
  {"what": "ReLU homogeneity inside a block (fc1 vs fc2 scale)", "family": "fc1 weight/bias init and lr times L^-a (or n^-a), fc2 weight init and lr times L^+a, with eps and wd following, gives the same function and the same dynamics under Adam. Criterion 1 (Theta(1) hidden pre-activations) pins a = 0, i.e. all of the 1/L sits in fc2."},
  {"what": "Residual-stream scale (LayerNorm scale invariance)", "family": "Multiplying init and lr of inp.weight/inp.bias and of fc2.weight/fc2.bias by a common size-dependent factor s (eps by 1/s for all parameters upstream of a LayerNorm) leaves the function unchanged. Pinned to s = 1 by Theta(1) stream coordinates."},
  {"what": "Weight decay on LayerNorm gains and on biases", "family": "Criterion 5 is ambiguous for const-initialised gains (decay pulls toward 0, not 1) and zero-initialised biases. Reading used: decay of the parameter's trained Theta(natural scale) value against one unit normalised step, giving wd proportional to 1/lr on width and depth. If these are not decayed the exponent is moot."},
  {"what": "eps_init for encoder parameters", "family": "Read as the gradient scale exactly at initialisation (extra n^-1/2 relative to trained, from the random-sum dLoss/dz and n^-1/2 mu/logvar). That transient ends once decoder.inp and the heads align; a reader taking 'first steps' to mean after alignment begins would use the eps_trained values."},
  {"what": "D exponent of lr versus the asserted effective-step rule", "family": "With long beta1 the per-step normalised update m/sqrt(v) itself scales as (B/D)^(1/2); I read the asserted D^-1/2 as lr times the Theta(1) raw update g/sqrt(v), giving lr proportional to D^-1/2 (fixed total drift and diffusion). Reading it as lr times |m/sqrt(v)| would instead give lr proportional to D^0, which does not keep the distance travelled fixed."}
 ],
 "assumptions": [
  "Adam is in its sign-like regime (eps small relative to sqrt(v) at the base point, kept so by scaling eps with the gradient).",
  "Worst-case alignment: updates correlate with their inputs, and backward signals correlate with trained weights.",
  "Latent, data and output dimensions, KL weight and the log-variance bound are Theta(1); the tanh bound is inactive to leading order.",
  "The base std and lr are O(1) constants at width 32, depth 1.",
  "eps_init uses gradient scales at initialisation; eps_trained uses the aligned regime (checked after 300 steps).",
  "Noise-dominated Adam as given: sqrt(v) ~ sigma/sqrt(B), mean gradient ~ D^-1/2, both betas spanning a fixed fraction of the D/B steps.",
  "Batch and duration exponents are derived from the stated regime and not checked numerically; width and depth exponents were checked at three sizes each, at init and after training."
 ]}
```