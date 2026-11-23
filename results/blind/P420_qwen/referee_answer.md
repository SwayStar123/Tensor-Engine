**Verdict: A for both cells (medium confidence).** The QK-norm gain gradient scales as n^(-1/2) only at initialisation and becomes width-independent once trained, which is exactly what A declared; B's flat -1/2 is the init-only value.

## Linked group 1: `q_norm.weight|eps|width` and `k_norm.weight|eps|width`

### Derivation

eps is added to sqrt(v̂), which is the size of the gain's gradient, so the question is how that gradient scales with n.

- **Gradient as a sum over heads.** The gain has length 8 and is shared by all n/8 query heads (n/16 key heads), so `dL/dg_i = Σ_heads Σ_positions (dL/dq̃_{h,t,i}) · q̂_{h,t,i}`.
- **Per-head term is Θ(1/n).** Under the agreed context cells (hidden init -1/2, head init -1, lr -1), stream gradients are Θ(1/n) per coordinate. Back through `o` they stay Θ(1/n) per head coordinate, at init and after training. This matches the agreed `q.weight` eps exponent of -1.
- **At init the sum is incoherent.** `o` and `head` are zero-mean and independent of the head outputs, so the n/8 terms have random signs: √n · 1/n = n^(-1/2).
- **After training the sum is coherent.** Updates to `o` (Θ(1/n) per entry, aligned with the head outputs) make each head's `dL/dy_h` correlate with `y_h`. The term `⟨y_h, ∂y_h/∂g_i⟩` has a head-independent sign, because raising a gain sharpens every head's attention the same way. The sum is then n · 1/n = Θ(1), exponent 0.
- **Cross-check.** `dL/dg` is the directional derivative of the loss along a direction that moves the function by Θ(1) (the agreed lr exponent 0), so it must be Θ(1) once the logits are non-degenerate. Only the n^(-1/2) logits at init suppress it.
- **Crossover.** The coherent part grows like lr·t against n^(-1/2), so wider models cross over sooner; asymptotically the trained value governs every step after the first few.

Criterion 4 cannot hold both at init and after training for this tensor. A's "open family, -1/2 at init, 0 trained, pick 0" is the correct description. Picking 0 is the better member: with 0 the ratio is off only in the first few steps (eps relatively too large by √n, a brief damping), whereas -1/2 makes the ratio drift like n^(-1/2) for the whole trained phase. The linked cells are consistent on both sides (depth -1, `q`/`k` weight eps -1); only the width exponent differs.

### Measurement

Setup: source model at depth 1, widths 32 to 1024, 6 seeds, agreed mu-P init and lr exponents, AdamW with negligible eps. The task was a fixed permutation of the previous token, with fresh batches of 2×16. I fitted the log-log slope of RMS(grad of gain) against n.

Predictions stated beforehand: both claims predict -1/2 at step 0. After training, A predicts a drift to 0 and B predicts it stays at -1/2.

| run (base std, base lr) | step | q_norm slope ± se | k_norm slope ± se |
|---|---|---|---|
| 0.1, 0.02 | 0 | -0.53 ± 0.05 | -0.53 ± 0.04 |
| 0.1, 0.02 | 8 | -0.40 ± 0.03 | -0.40 ± 0.04 |
| 0.1, 0.02 | 16 | -0.30 ± 0.04 | -0.32 ± 0.05 |
| 0.1, 0.02 | 32 | -0.20 ± 0.05 | -0.22 ± 0.04 |
| 0.1, 0.02 | 64 | -0.05 ± 0.06 | -0.00 ± 0.06 |
| 0.1, 0.02 | 128 | -0.17 ± 0.06 | -0.07 ± 0.06 |
| 0.1, 0.02 | 200 | -0.53 ± 0.11 | -0.47 ± 0.10 |
| 0.02, 0.03 | 0 | -0.51 ± 0.04 | -0.53 ± 0.04 |
| 0.02, 0.03 | 8 | -0.39 ± 0.06 | -0.37 ± 0.06 |
| 0.02, 0.03 | 32 | -0.18 ± 0.07 | -0.21 ± 0.07 |
| 0.02, 0.03 | 0–32 at base lr 0.003 | -0.5 to -0.6 throughout | same |

- **Init:** -1/2 is confirmed, as both claims predict.
- **Training:** the slope moves monotonically from -0.5 to about 0 by step 64, which is A's prediction and contradicts a flat -1/2.
- **Small lr:** with base lr 0.003 the slope stays near -0.5 for all 32 steps. That is the pre-asymptotic regime the derivation predicts (lr·t too small against n^(-1/2)), not support for B.
- **Step 200 is confounded:** the slope falls back to about -0.5, but by then wide models have fitted the task far better (loss 0.97 at n=512 against 2.94 at n=32), so their gradients shrink with the residual. I treat that point as not interpretable.
- **Limits:** the trained-regime slope of 0 is seen in one window (steps 64–128) of one configuration, and I did not normalise by the loss residual. That is why confidence is medium.

A referee reading "eps matched at the first step" would call this CONVENTION. The regime text ("after any fixed number of steps", worst-case trained alignment) favours the trained value.

```json
{"cells": [
 {"id": "blocks.*.attn.q_norm.weight|eps|width", "verdict": "A", "correct": "0 (open family: -1/2 at init only, 0 once trained)",
  "confidence": "medium", "measured": "step 0: -0.53 +- 0.05; step 32: -0.20 +- 0.05; step 64: -0.05 +- 0.06; step 128: -0.17 +- 0.06 (step 200: -0.53 +- 0.11, confounded by width-dependent loss convergence)",
  "why": "The shared 8-vector gain's gradient sums n/8 head terms of size 1/n: incoherent at init (n^-1/2) but coherent after o/head align (Theta(1)), so the quantity eps is added to is width-independent in the trained regime. A's declared family and its choice of 0 match this and the measured drift from -1/2 to about 0; B's -1/2 is only the init value."},
 {"id": "blocks.*.attn.k_norm.weight|eps|width", "verdict": "A", "correct": "0 (open family: -1/2 at init only, 0 once trained)",
  "confidence": "medium", "measured": "step 0: -0.53 +- 0.04; step 32: -0.22 +- 0.04; step 64: -0.00 +- 0.06; step 128: -0.07 +- 0.06 (step 200: -0.47 +- 0.10, confounded by width-dependent loss convergence)",
  "why": "Same mechanism as q_norm: the gain is shared by all n/16 key heads, giving an incoherent n^-1/2 gradient at init and a coherent Theta(1) gradient after training. The measured slope moves from -1/2 to about 0 with training, as A states and contrary to B's flat -1/2."}
]}
```
