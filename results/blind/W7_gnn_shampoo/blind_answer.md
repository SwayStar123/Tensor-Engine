I worked out the table from the theory and checked it numerically; one cell can't be confirmed in a short run. The `eps_trained` depth exponent for the shared edge encoder rests only on the task's alignment assumption, because 30 training steps were not enough to show that alignment.

**Checks run** (float64, CPU, `build()` applies the derived init; one-step updates are the first-step Shampoo update, which with negligible eps is the polar factor U·Vᵀ of G, and the first-step Adam update, sign(g)):
- **Coordinate scales at init**, widths 256/512/1024 and depths 2/8/32: the stream RMS stays about 1.1 and each block's output RMS × L stays about 0.97 at every size.
- **One step on one parameter, using the derived lr**: the change in each layer's output is the same at all three widths for every parameter (slopes within ±0.03). Along depth it is flat for every in-block parameter and goes as 1/L for `update.2.*` (slopes −0.99 and −1.00).
- **Gradient scale, used to set eps** (linear loss, 12 seeds; width 256/512/1024, depth 4/16/64):
  - Shampoo: the mean squared singular value s² has width slopes −1.02 (node encoder), −1.06 (edge encoder), between −0.03 and −0.07 (hidden weights) and +0.96 (`readout.2`). Its depth slopes are −2.00 to −2.01 (in-block weights), 0.00 (`update.2`) and −0.94 (edge encoder at init).
  - Adam: the gradient RMS |g| has width slope about −1 for every 1-d parameter except `readout.2.bias` (0). Its depth slopes are about −1 in-block, 0 for `update.2.bias` and −0.49 for the edge-encoder bias.
  - The readout and final-norm entries drift a little at small depth (−0.17 between the last two depths). I read this as a finite-depth effect, since the drift shrinks as depth grows.
- **Trained regime for the shared edge encoding**: I trained for 30 steps at width 64, depths 2/8/32, and measured how coherently the L layers' gradients onto `e` add up. Coherence stayed about 1 (random addition, as at init), so this short run on one batch does not show the full alignment.

## (a) Derivation

**What one optimizer step does.**
- **Shampoo (2-d weights).** For a gradient G = Σ s·u·vᵀ with r comparable singular values, both statistics have eigenvalues of about s² on those directions. The two inverse fourth roots give U = P_L·G·P_R ≈ Σ u·vᵀ: rank r, every singular value about 1, aligned with the inputs. So ΔW = lr·U has spectral norm lr. Applied to an input x of norm ‖x‖ in the gradient's span, it changes the output by lr·‖x‖ in norm. Keeping output coordinates changing by Θ(1) needs lr ∝ √(f_out/f_in) (the spectral μP condition):
  - hidden n×n and n×2n weights: lr width exponent 0;
  - encoders (n×4, n×3): +1/2;
  - `readout.2` (1×n): −1/2.
- **Adam (1-d).** The update is ±1 per coordinate, so Δ = lr per coordinate, which gives lr width exponent 0 for every bias and LayerNorm parameter.

**Init (spectral condition, std scaled by its fan-in).**
- Hidden weights: −1/2.
- Encoders: 0 (their fan-in is fixed).
- `readout.2`: −1 (μP readout). With std 1/√n, the trained, aligned features would push the output to order √n.

**Depth (no multiplier available).** This is the depth-μP case with a 1/L block multiplier, folded into the block's output layer: W₂' = W₂/L.
- `update.2.weight` gets init depth −1 and lr depth −1; `update.2.bias` gets lr depth −1.
- Its effective weight L·W₂' stays order 1, so the features inside each block still move by Θ(1) per step (the block is not lazy). The block output moves by order 1/L, and L blocks sum to an order-1 function change.
- Shampoo and Adam cancel the 1/L in the backward signal, so every other in-block lr has depth exponent 0.
- The node and edge encoders and the readout have depth exponent 0.

**Eps.** It is set from the gradient scales: δ is the backward signal at a layer's output and x its input.
- Shampoo: eps ∝ s², with s ≈ ‖δ‖·‖x‖ when the rank is fixed.
- Adam: eps ∝ |g| per coordinate.
- The backward coordinate scales follow from μP and the 1/L blocks: about 1/n in the stream, 1/(nL) inside blocks, O(1) at the output.
- That gives these s² exponents (width, depth):
  - node encoder: (−1, 0);
  - in-block weights except `update.2`: (0, −2);
  - `update.2`: (0, 0);
  - `readout.0`: (0, 0);
  - `readout.2`: (+1, 0).
- And these |g| exponents (width, depth): in-block 1-d parameters (−1, −1); `update.2.bias`, node-encoder bias, final norm and `readout.0.bias` (−1, 0); `readout.2.bias` (0, 0).
- The one place where init and the trained regime differ is the **shared edge encoding**. Its gradient is a sum of L per-layer terms, each about 1/(nL) per coordinate:
  - at init these terms are independent, so the sum is about √L/(nL);
  - in the trained, aligned regime they add coherently, so the sum is about 1/n.
- So for the edge encoder, `eps_init` has depth exponent −1 for the weight and −1/2 for the bias, while `eps_trained` has 0 for both. The stream gradient has the same √L effect, but the identity path dominates it, so it carries no exponent.

**Weight decay.**
- In the trained regime every parameter is at the same scale as its accumulated lr-sized updates; for hidden weights and LayerNorm gains, init and updates are also the same scale.
- So keeping decay comparable to the update means lr·wd stays fixed, and wd ∝ 1/lr: the wd exponent is the negative of the lr exponent everywhere.
- This is ambiguous for `readout.2`. Measured against its random init part (W₀x ≈ n^−1/2), wd would scale as n¹. I used the trained, aligned reading, which gives +1/2.

## (b) Assumptions
- I take the trained regime with worst-case alignment. That covers the coherent sum over layers onto the shared edge encoding; the 30-step run did not reproduce it.
- Gradient ranks are fixed (widths are above the per-step input counts), with flat spectra and statistics that match the gradient (the task's premises).
- With beta fixed, momentum and EMA history change scales only by a constant factor.
- The block's contribution is scaled by 1/L by folding the depth-μP 1/L multiplier into `update.2` (init and lr); with Shampoo and Adam the gradient-scale differences that folding creates show up only in eps.
- dL/dy is O(1) (a scalar MSE target).

## (c) Table

```json
{"axes": ["width", "depth"],
 "knobs": {},
 "params": {
  "node_encoder.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "node_encoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "edge_encoder.weight": {"init_std": {"width": "0", "depth": "0"}, "lr": {"width": "1/2", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "-1/2", "depth": "0"}},
  "edge_encoder.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1/2"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.receiver.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.receiver.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.sender.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_in.edge.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_out.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.message_out.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.update.0.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "-2"}, "eps_trained": {"width": "0", "depth": "-2"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.update.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "-1"}, "eps_trained": {"width": "-1", "depth": "-1"}, "wd": {"width": "0", "depth": "0"}},
  "layers.*.update.2.weight": {"init_std": {"width": "-1/2", "depth": "-1"}, "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "layers.*.update.2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "-1"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "1"}},
  "norm.weight": {"init_std": "const", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "norm.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "readout.0.weight": {"init_std": {"width": "-1/2", "depth": "0"}, "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "readout.0.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "-1", "depth": "0"}, "eps_trained": {"width": "-1", "depth": "0"}, "wd": {"width": "0", "depth": "0"}},
  "readout.2.weight": {"init_std": {"width": "-1", "depth": "0"}, "lr": {"width": "-1/2", "depth": "0"}, "eps_init": {"width": "1", "depth": "0"}, "eps_trained": {"width": "1", "depth": "0"}, "wd": {"width": "1/2", "depth": "0"}},
  "readout.2.bias": {"init_std": "zero", "lr": {"width": "0", "depth": "0"}, "eps_init": {"width": "0", "depth": "0"}, "eps_trained": {"width": "0", "depth": "0"}, "wd": {"width": "0", "depth": "0"}}
 },
 "open": [
  {"what": "readout.2.weight wd: criterion 5 measured against the random init part (W0 x ~ n^-1/2) instead of the trained aligned part", "family": "width exponent in [1/2, 1]; picked 1/2 (trained, aligned reading, lr*wd fixed)"},
  {"what": "update.2.weight init depth exponent: the stream stays stable for any exponent <= -1/2; criterion 3 (Theta(1/L) per block at init) fixes it", "family": "-1/2 (depth-muP alpha=1/2 at init) .. -1; zero init is also stable; picked -1"},
  {"what": "edge encoder eps depth exponent depends on whether the L per-layer gradient contributions add randomly (init, confirmed numerically) or coherently (trained, assumed; 30 steps did not show it)", "family": "weight: -1 (init) .. 0 (trained); bias: -1/2 .. 0"},
  {"what": "wd for LayerNorm gains and biases and for 1-d biases: criterion 5 applies formally; users often do not decay them", "family": "wd = -(lr exponent) if decayed; any value if wd = 0"}
 ],
 "assumptions": [
  "Shampoo with -1/4 roots, gradient diagonal in the eigenbases and a flat spectrum gives U = sum u v^T: rank r, singular values ~1 (premises of the task)",
  "Gradient rank r is fixed (widths above the per-step input counts 24/144/4); history adds at most a constant factor of directions",
  "muP spectral condition: lr ∝ sqrt(fan_out/fan_in), init spectral norm ∝ sqrt(fan_out/fan_in), readout init ∝ 1/n",
  "Depth: CompleteP/depth-muP with a 1/L block multiplier, folded into update.2 init and lr; with Shampoo and Adam the folding affects only eps",
  "Worst-case alignment in the trained regime, including coherent summation of the L layers' gradients onto the shared edge encoding",
  "eps sized to s^2 (Shampoo Gram eigenvalues) or |g| (Adam sqrt v), from backward coordinate scales of 1/n in the stream and 1/(nL) inside blocks",
  "wd: lr*wd kept fixed, since every trained parameter is at the scale of its accumulated lr-sized updates (wd exponent = -(lr exponent))",
  "dL/dy = O(1) for the scalar MSE; batch, graphs and step count fixed"
 ]}
```

The check scripts are in `/tmp/claude-0/-home-user/09b6f4dd-198f-5cda-88a7-ad9584f89181/scratchpad/` (`check.py`, `check3.py`, `check4.py`).
