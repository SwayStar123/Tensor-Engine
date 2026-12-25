# F200-V23b blind hand derivation (committed before running the engine)

Width n = channels C (all stages C_i = 2^i C, so every channel count is Θ(n)); spatial size, kernel
area (49, 16, 4), classes K, the MLP ratio 4 are O(1). Exponents e mean "∝ n^e".
Gauge: multiplier n^0 for every layer (TP5 Table 3 "μP with multipliers folded into init/lr").
abc-symmetry for comparison with other gauges: (mult a, init b, lr c) ~ (a+θ, b−θ, c−2θ) for SGD,
(a+θ, b−θ, c−θ) for Adam/sign/Muon (scale-invariant updates).
Convention: backprop signal at a width-n activation is Θ(1/n) per coordinate (μP).
Weight decay (AdamW): λ·lr kept the size of the update ⇒ λ·lr ∝ lr·n^0 relative, i.e. λ exponent = −(lr exponent) with
"independent" wd, or λ n^0 with PyTorch-coupled wd (decay ∝ lr·λ·W tracks the update only if lr·λ is O(1)-relative... stated, not checked).

Roles by fan-in/fan-out (derived from structure):
- input-like: fan_in O(1), fan_out Θ(n): stem patchify conv 4x4/4 (3·16 → C).
- vector-like (per-channel, no contraction over width): depthwise 7x7 weight (C×1×7×7, fan_in 49), all biases,
  LayerNorm gains/biases, layer-scale γ (init 1e-6, a constant).
- hidden: fan_in, fan_out Θ(n): pwconv1 (C→4C), pwconv2 (4C→C), downsample conv 2x2/2 (4C_i → 2C_i).
- output: head Linear C_last → K.

| tensor | init std | mult | SGD lr | Adam(W) lr | sign lr | Muon lr |
|---|---|---|---|---|---|---|
| stem conv (input) | 0 | 0 | +1 | 0 | 0 | +1/2 (orthogonalised n×48: entries n^-1/2) |
| depthwise 7x7 (vector-like) | 0 | 0 | +1 | 0 | 0 | +1/2 if Muon runs on the C×49 reshape; natural: Adam rule 0 |
| biases, LN gain/bias, layer-scale γ | 0 (init const) | 0 | +1 | 0 | 0 | not a matrix: Adam rule 0 |
| pwconv1, pwconv2, downsample conv (hidden) | −1/2 | 0 | 0 | −1 | −1 | 0 (√(fan_out/fan_in)=O(1)) |
| head (output) | −1 (or zero init) | 0 | −1 | −1 | −1 | −1/2 (K×n: entries n^-1/2) |

Notes. Sign = Adam with ε→0 / β→0: same exponents. LN does not change any width exponent (it rescales Θ(1) to Θ(1)).
Layer scale is a per-channel vector multiplying the residual branch: by width it is just vector-like; its 1e-6 init is an
O(1) base constant. Adam ε: tracks the gradient it is added to: hidden/input/vector grads Θ(1/n)·(…) ⇒ ε ∝ n^-1 for
vector-like and input (grad Θ(1/n)), hidden grads Θ(1/n) per entry ⇒ ε ∝ n^-1, output grad Θ(1) ⇒ ε n^0.
