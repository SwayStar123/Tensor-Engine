# Referee report: Mamba-2 regressor, disputed width exponents

**Outcome:** A is right on the `B_proj` / `C_proj` init std (−1) and on every `eps_init` cell; B is right on every `eps_trained` cell. Neither side's table is fully correct.

## Setup

- Source model as given, depth 1, CPU, PyTorch 2.15.
- Agreed coefficients from the context rows: `head.weight` init n⁻¹, the n⁻¹ learning rates on the matrix parameters, and so on.
- Base lr 0.01, eps ≈ 0 (so Adam is a pure normalised step), wd 0.
- Teacher-generated targets, fresh batches of 2×8 per step.
- Slopes are log-log least squares over all (width, seed) points with their standard error; "top-3" is the slope over the three largest widths.
- Gradient and init measurements: widths 64–2048, 4 seeds. Stability test: widths 64–4096, 4 seeds.
- Every experiment was run for both members of the disputed init (width exponent −1 and −1/2).
- Not done: the depth axis (not disputed), and a 100-step repeat of the stability test, which I stopped before it finished.

## Group 1: `B_proj` / `C_proj` init std

**Derivation.** `B_proj` and `C_proj` map the width-n stream to a fixed 8 coordinates, so they are output-like, the same as `head.weight` (agreed at −1).

- With std ∝ n⁻¹ᐟ², the gradient reaching the stream through this path is `W_Bᵀ δ_B`, with coordinates n⁻¹ᐟ²·δ_B.
- Once training aligns things, δ_B is Θ(1), because B and C touch all 2n channels. This path then dominates the usual n⁻¹ stream gradient.
- Adam's update of the upstream stream writers (encoder, pre-norm gain) therefore has signs correlated with `W_B`, and the resulting change in the B pre-activation is Σⱼ W_B[k,j]·Δuⱼ ~ n·n⁻¹ᐟ² = √n.
- That violates criterion 1 after training. With std ∝ n⁻¹ the same sum is O(1).
- The cost of −1 is that B and C start at n⁻¹ᐟ² and the SSM path is n⁻¹ at init while the `D·x` skip keeps the block alive. They reach Θ(1) after one step, since lr n⁻¹ times n aligned coordinates is Θ(1).
- So the "family [−1, −1/2]" B declares is not a free direction; only −1 survives.

**Predictions before measuring.** For the change in B/C pre-activation from one step on the stream-side parameters, taken after 30 training steps, per unit lr: member −1/2 should slope toward +1/2, member −1 should slope ≤ 0.

| quantity | member −1 | member −1/2 |
|---|---|---|
| B pre-activation rms at init | −0.60 ± 0.05 | −0.10 ± 0.05 |
| C pre-activation rms at init | −0.43 ± 0.05 | +0.07 ± 0.05 |
| ΔB pre-act, one stream step at init | −0.54 ± 0.05 | −0.05 ± 0.06 |
| ΔB pre-act, one stream step after 30 steps | −0.21 ± 0.05 (top-3 −0.16) | **+0.39 ± 0.05 (top-3 +0.62)** |
| ΔC pre-act, one stream step after 30 steps | −0.12 ± 0.04 (top-3 +0.10) | **+0.48 ± 0.06 (top-3 +0.83)** |
| B pre-activation rms after 30 steps | −0.06 ± 0.04 | +0.15 ± 0.03 (top-3 +0.35) |
| C pre-activation rms after 30 steps | +0.01 ± 0.04 | +0.19 ± 0.04 (top-3 +0.31) |
| logit rms after 30 steps | +0.01 ± 0.02 | +0.01 ± 0.02 |

- The step taken at init does not separate the claims (inconclusive); the alignment constant is small there because dt is 10⁻³–10⁻¹.
- The trained-regime step does separate them: the −1/2 member grows with width (geometric means 3.5 → 13 for B, 2.7 → 19 for C over 64 → 4096), and the −1 member does not.
- The logits had not blown up at 30 steps for either member; the growth is in the B/C pre-activations.

**Verdict: A (−1).** Confidence is medium rather than high for two reasons: the measured growth is still pre-asymptotic, and a reader who counts B and C as "hidden coordinates that must be Θ(1) at init" would object to −1. I read them as fixed-dimension, logit-like quantities, where criterion 1 only asks for O(1).

## Group 1: eps cells

**Derivation.** With `dL/dy_i ~ n⁻¹`:

- The gradient at the B pre-activation is δ_B,k = Σ over 2n channels of `dL/dy_i · dt · x_i · C_k`.
- At init the sum is unaligned (√n·n⁻¹) and C ~ n⁻¹ᐟ² under the −1 init, so δ_B ~ n⁻¹.
- That gives `B_proj.weight` and `conv_B.bias` gradients ~ n⁻¹, and `conv_B.weight` (which multiplies by the n⁻¹ᐟ² projection output) ~ n⁻³ᐟ².
- After training the sum is aligned (n·n⁻¹) and B, C are Θ(1), so all three are Θ(1) in width.
- The same holds for the C side.

**Predictions.** A: −1 / −3/2 / −1 at init and after training. B: −1/2 at init (for its −1/2 member) and 0 after training.

| parameter | grad at init, member −1 | grad at init, member −1/2 | grad after 30 steps, member −1 |
|---|---|---|---|
| `B_proj.weight` | −1.01 ± 0.09 | −0.49 ± 0.08 | −0.18 ± 0.09 (top-3 +0.06) |
| `conv_B.weight` | −1.59 ± 0.08 | −0.55 ± 0.07 | −0.21 ± 0.08 (top-3 −0.01) |
| `conv_B.bias` | −1.08 ± 0.07 | −0.55 ± 0.07 | −0.14 ± 0.09 (top-3 −0.01) |
| `C_proj.weight` | −1.17 ± 0.09 | −0.60 ± 0.08 | −0.06 ± 0.09 (top-3 +0.22) |
| `conv_C.weight` | −1.71 ± 0.09 | −0.62 ± 0.08 | −0.15 ± 0.08 (top-3 +0.19) |
| `conv_C.bias` | −1.25 ± 0.07 | −0.69 ± 0.08 | −0.07 ± 0.08 (top-3 +0.07) |

Controls on agreed cells: `x_proj.weight` −1.03 ± 0.03 and `D` −0.99 ± 0.03 at init, both agreed at −1.

- **`eps_init`: A.** Each side's numbers match the measurement for its own init member, and B itself states A's values for the −1 member. Since −1 is the right init, A's values are the right ones.
- **`eps_trained`: B (0).** After training the gradients are flat in width, nowhere near A's −1 / −3/2. The same holds from the −1/2 member (−0.10 to +0.01).

## Group 2: `dt_proj.weight`, `dt_bias`, `A_log` eps

**Derivation.** Each head's step and decay act on 16 channels (fixed), so there is no width-growing sum. The gradient is ~ n⁻¹ times the size of the SSM term, which is proportional to B·C.

- At init under the −1 member, B·C ~ n⁻¹, so the gradient is n⁻².
- After training B·C is Θ(1), so the gradient is n⁻¹.
- `dt_proj.weight` is that per-head gradient times a Θ(1) stream coordinate, so it has the same exponents.

**Predictions.** A: −2 at init and after training. B: −1 at init and after training.

| parameter | grad at init, member −1 | grad at init, member −1/2 | grad after 30 steps, member −1 |
|---|---|---|---|
| `dt_proj.weight` | −2.13 ± 0.09 | −1.05 ± 0.09 | −0.90 ± 0.08 (top-3 −0.70) |
| `dt_bias` | −2.07 ± 0.10 | −1.03 ± 0.10 | −0.89 ± 0.08 (top-3 −0.75) |
| `A_log` | −2.15 ± 0.10 | −1.07 ± 0.10 | −0.78 ± 0.12 (top-3 −0.75) |

- **`eps_init`: A (−2)**, following from the −1 init.
- **`eps_trained`: B (−1).** The measured slopes are −0.8 to −0.9, clearly not −2. They sit a little shallower than −1, consistent with the agreed `D` control drifting the same way after training (−0.76 ± 0.03).

One caveat on all `eps_init` cells under the −1 init: B and C become Θ(1) in width after a single step, so the init-time gradient scale only describes the very first step or two. I judged `eps_init` on the gradient at initialisation, as the question defines it.

```json
{"cells": [
{"id": "blocks.*.mixer.B_proj.weight:init_std:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "trained-regime one-step change of B pre-activation: +0.39 +- 0.05 (top-3 widths +0.62) with init -1/2, -0.21 +- 0.05 with init -1", "why": "B_proj is output-like (fixed fan-out 8), so with std n^-1/2 the Adam updates of upstream stream writers align with W_B and move the B pre-activation by sqrt(n) once trained, violating stability. The declared family [-1,-1/2] is therefore not free; -1 is required, at the price of B ~ n^-1/2 at init."},
{"id": "blocks.*.mixer.B_proj.weight:eps_init:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "-1.01 +- 0.09 (init -1); -0.49 +- 0.08 (init -1/2)", "why": "Each claim matches the measured gradient scale for its own init member, and B itself states -1 for the -1 member. Since the -1 init is the stable one, -1 is correct."},
{"id": "blocks.*.mixer.B_proj.weight:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.18 +- 0.09 (top-3 widths +0.06)", "why": "After training B and C are Theta(1) and the sum over 2n channels in dL/dB is aligned, so the gradient is Theta(1) in width. The measured slope is near 0 and far from A's -1."},
{"id": "blocks.*.mixer.conv_B.weight:eps_init:width", "verdict": "A", "correct": "-3/2", "confidence": "medium", "measured": "-1.59 +- 0.08 (init -1); -0.55 +- 0.07 (init -1/2)", "why": "At init under the -1 member the gradient at the conv output is n^-1 and the conv input (B_proj output) is n^-1/2, giving n^-3/2. The measurement matches A for the correct init member."},
{"id": "blocks.*.mixer.conv_B.weight:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.21 +- 0.08 (top-3 widths -0.01)", "why": "After training both the conv input and the gradient at its output are Theta(1) in width. The measured slope is near 0, not -3/2."},
{"id": "blocks.*.mixer.conv_B.bias:eps_init:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "-1.08 +- 0.07 (init -1); -0.55 +- 0.07 (init -1/2)", "why": "The bias gradient is the gradient at the B pre-activation: unaligned sum sqrt(n)*n^-1 times C ~ n^-1/2, i.e. n^-1 under the -1 init. The measurement matches A for the correct init member."},
{"id": "blocks.*.mixer.conv_B.bias:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.14 +- 0.09 (top-3 widths -0.01)", "why": "After training the channel sum is aligned and C is Theta(1), so the gradient is Theta(1) in width. The measured slope is near 0, not -1."},
{"id": "blocks.*.mixer.C_proj.weight:init_std:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "trained-regime one-step change of C pre-activation: +0.48 +- 0.06 (top-3 widths +0.83) with init -1/2, -0.12 +- 0.04 with init -1", "why": "Same mechanism as B_proj: a fixed-fan-out reader of the stream with n^-1/2 init lets aligned stream updates move its output by sqrt(n) after training. Only -1 keeps the C pre-activation O(1)."},
{"id": "blocks.*.mixer.C_proj.weight:eps_init:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "-1.17 +- 0.09 (init -1); -0.60 +- 0.08 (init -1/2)", "why": "Each claim matches the measurement for its own init member, and the -1 member is the stable one. At init the gradient is sqrt(n)*n^-1*B with B ~ n^-1/2, i.e. n^-1."},
{"id": "blocks.*.mixer.C_proj.weight:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.06 +- 0.09 (top-3 widths +0.22)", "why": "After training dL/dC is an aligned sum over 2n channels of n^-1 terms times Theta(1) state, so it is Theta(1). The measured slope is consistent with 0 and excludes -1."},
{"id": "blocks.*.mixer.conv_C.weight:eps_init:width", "verdict": "A", "correct": "-3/2", "confidence": "medium", "measured": "-1.71 +- 0.09 (init -1); -0.62 +- 0.08 (init -1/2)", "why": "Gradient n^-1 at the conv output times conv input n^-1/2 under the -1 init gives n^-3/2. The measurement matches A for the correct init member, if slightly steeper."},
{"id": "blocks.*.mixer.conv_C.weight:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.15 +- 0.08 (top-3 widths +0.19)", "why": "After training the conv input and the gradient at its output are both Theta(1) in width. The measured slope is near 0, not -3/2."},
{"id": "blocks.*.mixer.conv_C.bias:eps_init:width", "verdict": "A", "correct": "-1", "confidence": "medium", "measured": "-1.25 +- 0.07 (init -1); -0.69 +- 0.08 (init -1/2)", "why": "The bias gradient equals the gradient at the C pre-activation, n^-1 at init under the -1 member. The measurement supports A for the correct init member, somewhat steeper than -1."},
{"id": "blocks.*.mixer.conv_C.bias:eps_trained:width", "verdict": "B", "correct": "0", "confidence": "medium", "measured": "-0.07 +- 0.08 (top-3 widths +0.07)", "why": "Aligned channel sum and Theta(1) state after training make the gradient Theta(1) in width. The measured slope is consistent with 0 and excludes -1."},
{"id": "blocks.*.mixer.dt_proj.weight:eps_init:width", "verdict": "A", "correct": "-2", "confidence": "medium", "measured": "-2.13 +- 0.09 (init -1); -1.05 +- 0.09 (init -1/2)", "why": "A head's step touches 16 channels, so its gradient is n^-1 times the SSM term B.C, which is n^-1 at init under the required -1 init of B_proj/C_proj. B's -1 is right only for the unstable -1/2 member."},
{"id": "blocks.*.mixer.dt_proj.weight:eps_trained:width", "verdict": "B", "correct": "-1", "confidence": "high", "measured": "-0.90 +- 0.08 (top-3 widths -0.70)", "why": "After training B.C is Theta(1), so the per-head gradient is n^-1 with no width-growing sum. The measured slope is near -1 and far from -2."},
{"id": "blocks.*.mixer.dt_bias:eps_init:width", "verdict": "A", "correct": "-2", "confidence": "medium", "measured": "-2.07 +- 0.10 (init -1); -1.03 +- 0.10 (init -1/2)", "why": "Same as dt_proj: n^-1 per channel times B.C ~ n^-1 at init under the -1 init. The measurement matches A for the correct init member."},
{"id": "blocks.*.mixer.dt_bias:eps_trained:width", "verdict": "B", "correct": "-1", "confidence": "high", "measured": "-0.89 +- 0.08 (top-3 widths -0.75)", "why": "Once B and C are Theta(1) the gradient is a fixed 16-channel sum of n^-1 terms. The measured slope is near -1, not -2."},
{"id": "blocks.*.mixer.A_log:eps_init:width", "verdict": "A", "correct": "-2", "confidence": "medium", "measured": "-2.15 +- 0.10 (init -1); -1.07 +- 0.10 (init -1/2)", "why": "A_log acts only through the decay of the state, which is proportional to B.C ~ n^-1 at init under the -1 init, times n^-1 per channel. The measurement matches A for the correct init member."},
{"id": "blocks.*.mixer.A_log:eps_trained:width", "verdict": "B", "correct": "-1", "confidence": "high", "measured": "-0.78 +- 0.12 (top-3 widths -0.75)", "why": "After training the state is Theta(1) and the gradient is a fixed 16-channel sum of n^-1 terms. The measured slope is near -1 (slightly shallow, like the agreed D control) and excludes -2."}
]}
```
