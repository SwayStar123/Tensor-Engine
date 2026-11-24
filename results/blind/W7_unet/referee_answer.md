# Referee report: q / k epsilon and k.bias cells of the three 4×4 attention blocks

The three linked groups behave identically, so the verdicts are the same in each:

- **`eps_init` width for q.weight, q.bias, k.weight:** B (−5/4), medium confidence.
- **`eps_trained` width for q.weight, q.bias, k.weight:** A (−3/4), high confidence.
- **All k.bias cells:** EQUIVALENT, high confidence.

Neither side is right on both epsilon readings: each gave one exponent for both, and the measured gradient scale changes between the first steps and the trained regime.

## Setup

- **Model and coefficients:** the given source, with every agreed coefficient taken from the context rows as `base × (n/32)^e_width × (L/1)^e_depth`.
- **Base constants:** lr 2e-3, wd 1e-2, eps 1e-12. The eps is deliberately negligible so the disputed eps values cannot influence the quantity being measured.
- **Data:** fresh batch of 4 each step, cosine schedule, x0 drawn from 8 smooth prototype images.
- **Width sweep:** n = 16, 32, 64, 128, 256 at depth 1, with 4–6 seeds.
- **Depth sweep:** L = 1, 2, 4, 8 at n = 32, with 3 seeds.
- **Measured quantity:** RMS of the gradient, which is what eps is added to (via √v̂). Slopes are log-log least squares over all (size, seed) points, ± standard error.
- **My own choices, not from the context rows:**
  - `conv_in.weight` uses init 0 / lr 0 in width.
  - The 600-step run uses a 5× base-lr multiplier on q and k. This is a base constant, not an exponent, and makes alignment arrive within a CPU-sized run.
- **Control:** `v.weight` of the same block, whose agreed eps exponent is −1.

## q.weight, q.bias, k.weight — eps, width

**Derivation.** With the agreed init (−3/4), q and k coordinates are n^(−1/4); this was measured at −0.25 ± 0.003. The gradient chain is:

- dL/dq_i = Σ_j (dL/dlogit_ij) · k_j / √n, so the q gradient is (dL/dlogit) × n^(−1/4) × n^(−1/2).
- The weight gradient multiplies by Θ(1) GroupNorm tokens and the bias gradient sums over 64 token positions, so both inherit that scale. k is the mirror image.
- dL/dlogit_ij = p_ij · Σ_c (dL/da_ic)(v_jc − a_ic), a sum of n terms of size 1/n.
- **First steps:** dL/da is not yet aligned with the token-specific value differences, so the sum is random: dL/dlogit ~ n^(−1/2) and the gradient is n^(−5/4).
- **Trained:** the sum is coherent: dL/dlogit ~ Θ(1) and the gradient is n^(−3/4).

The first non-zero q/k gradient appears at the third step, because `out.weight` and `proj_out.weight` are zero-initialised.

**Predictions before measuring.** A predicts −0.75 in both windows; B predicts −1.25 in both. Relative to the `v.weight` control, A predicts +0.25 and B predicts −0.25.

**First steps (rms over steps 2–30, 4 seeds, 5 widths):**

| block | q.weight | q.bias | k.weight | v.weight (control, agreed −1) | dL/dq | dL/dlogit |
|---|---|---|---|---|---|---|
| down.1 | −1.27 ± 0.04 | −1.21 ± 0.06 | −1.27 ± 0.04 | −1.26 ± 0.03 | −1.33 ± 0.04 | −0.60 ± 0.03 |
| mid | −1.26 ± 0.04 | −1.13 ± 0.04 | −1.24 ± 0.04 | −1.23 ± 0.03 | −1.33 ± 0.04 | −0.61 ± 0.03 |
| up.0 | −1.31 ± 0.04 | −1.19 ± 0.04 | −1.30 ± 0.04 | −1.15 ± 0.03 | −1.46 ± 0.04 | −0.72 ± 0.03 |

**Trained (mean over steps 400–600):**

| block | q.weight | q.bias | k.weight | v.weight (control) | dL/dlogit |
|---|---|---|---|---|---|
| down.1 | −0.74 ± 0.02 | −0.72 ± 0.02 | −0.75 ± 0.02 | −0.96 ± 0.02 | +0.09 ± 0.02 |
| mid | −0.70 ± 0.03 | −0.68 ± 0.03 | −0.71 ± 0.03 | −0.91 ± 0.03 | +0.08 ± 0.03 |
| up.0 | −0.74 ± 0.03 | −0.72 ± 0.03 | −0.74 ± 0.03 | −0.96 ± 0.02 | −0.01 ± 0.03 |

The slope moves monotonically between the two regimes as dL/dlogit goes from about −0.6 to 0. For `down.q.weight` it reads −1.30 at steps 10–30, −1.08 at 50–100, −0.84 at 100–200 and −0.74 from step 200 on.

**Caveats on the early window:**

- The agreed control also runs steep there (−1.15 to −1.26), so q/k relative to the control is only about 0 to −0.16. That is short of B's −0.25, though well away from A's +0.25.
- In the very first non-zero steps (3–5) the raw slopes are shallower: q.weight −1.00 to −1.08, q.bias −0.80 to −0.94. These are pre-asymptotic and noisy.
- Without the 5× q/k multiplier, at 200 steps, the slopes were only part-way (−0.98 to −1.15). The transition time depends on the base lr.

**Verdicts.**

- `eps_trained`: A (−3/4). The measurement matches A within one or two standard errors and is 0.5 from B, and the relative gap to the control (+0.21 to +0.22) matches A's +0.25.
- `eps_init`: B (−5/4). The mechanism is measured directly (dL/dlogit slope ≈ −0.5 to −0.7, dL/dq ≈ −1.3), and the raw slopes sit at B. Confidence is medium because of the steep control and the shallow steps 3–5.

**Consistency with linked cells.** A's family (eps = −1/2 − a, with a = 1/4) gives −3/4, which is consistent with the agreed init and lr and is the trained value. A's error is carrying the aligned value back to the first steps; B's is carrying the unaligned value forward. The q-against-k split is not in dispute: both sides use a = b = 1/4, and q and k slopes agree within error.

## k.bias — lr, eps_init, eps_trained, wd; width and depth

**Derivation.** Adding b_k to every key adds q_i·b_k/√d to every logit of query i. Softmax over keys cancels that shift exactly, so the output does not depend on k.bias and its gradient is identically zero. No exponent is determined, and none has any effect.

**Predictions.** Both sides predict zero gradient and zero function effect. A says so explicitly ("no effect"); B gives no exponent.

**Measurement.**

| quantity | k.bias | q.bias (for scale) |
|---|---|---|
| gradient RMS, all widths, all steps | 1e-12 to 1.5e-9 (float32 round-off) | 4e-6 to 1.3e-4 |
| gradient RMS, depth 1–8 | 2e-12 to 2e-11 | 6e-6 to 8e-5 |
| output RMS change per unit random perturbation, trained model | ≈ 1e-7 (round-off; output RMS ≈ 0.8) | 1e-3 to 2e-2 |

No slope is meaningful, so there is nothing to fit.

**Practical note.** With my negligible eps (1e-12, below the round-off gradient), Adam normalised the round-off and k.bias random-walked to about 0.03, with no function effect. Any exponent that keeps eps above round-off leaves k.bias at exactly zero; weight decay on a zero tensor does nothing either.

**Verdict.** EQUIVALENT under the softmax shift invariance. A's listed numbers and B's "no exponent" describe the same function. The two `up.0` `eps_trained` cells, judged by derivation, follow from the same invariance and are consistent with the measured cells.

```json
{"cells": [
{"id":"down.1.blocks.*.attn.q.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.27 +- 0.04 (rms steps 2-30)","why":"In the first steps dL/dlogit is an unaligned sum (measured slope -0.60), giving a q gradient of n^-5/4, and the raw slope sits at B, 0.5 from A. The agreed v.weight control is also steep here (-1.26), so the margin relative to it is smaller than the raw slope suggests."},
{"id":"down.1.blocks.*.attn.q.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.74 +- 0.02 (steps 400-600)","why":"After training dL/dlogit is Theta(1) (measured slope +0.09), so the gradient is n^-1/4 * n^-1/2 = n^-3/4. The slope matches A and is 0.5 from B, with the v.weight control at -0.96."},
{"id":"down.1.blocks.*.attn.q.bias|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.21 +- 0.06 (rms steps 2-30)","why":"The bias gradient is the token sum of dL/dq, which is n^-5/4 while dL/dlogit is unaligned (slope -0.60). The slope is at B, though steps 3-5 alone read shallower (-0.80) and are pre-asymptotic."},
{"id":"down.1.blocks.*.attn.q.bias|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.72 +- 0.02 (steps 400-600)","why":"Aligned dL/dlogit is Theta(1), so the bias gradient scales as n^-3/4. The measured slope matches A and is 0.5 from B."},
{"id":"down.1.blocks.*.attn.k.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.27 +- 0.04 (rms steps 2-30)","why":"k mirrors q: gradient = dL/dlogit * q-coordinate / sqrt(n), with dL/dlogit ~ n^-1/2 early. The raw slope sits at B, with the same steep-control caveat as q.weight."},
{"id":"down.1.blocks.*.attn.k.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.75 +- 0.02 (steps 400-600)","why":"With dL/dlogit Theta(1) after training the k gradient is n^-3/4. The measured slope matches A and is 0.5 from B."},
{"id":"down.1.blocks.*.attn.k.bias|lr|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (1e-12 to 1.5e-9, vs 1e-5 to 1e-4 for q.bias)","why":"k.bias adds the same q_i.b_k to every logit of a query, which softmax cancels exactly, so the gradient is zero. A's listed exponent (declared to have no effect) and B's missing one give the same function."},
{"id":"down.1.blocks.*.attn.k.bias|lr|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (2e-12 to 2e-11) at depth 1-8","why":"Softmax shift invariance makes k.bias gradient-free and function-irrelevant at every depth. Both declarations describe the same behaviour."},
{"id":"down.1.blocks.*.attn.k.bias|eps_init|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off from the first step at all widths","why":"The quantity eps is added to is identically zero, so no exponent is determined. Any eps above round-off leaves k.bias at zero under either claim."},
{"id":"down.1.blocks.*.attn.k.bias|eps_init|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off at depth 1-8","why":"The gradient is zero by softmax shift invariance at any depth. A's -1 and B's no-exponent are functionally identical."},
{"id":"down.1.blocks.*.attn.k.bias|eps_trained|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off after 600 steps at all widths","why":"The invariance is exact and does not depend on training, so the gradient stays zero. Both claims give the same function."},
{"id":"down.1.blocks.*.attn.k.bias|eps_trained|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off after training at depth 1-8","why":"The gradient is zero by softmax shift invariance regardless of depth or training. Both claims give the same function."},
{"id":"down.1.blocks.*.attn.k.bias|wd|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 1e-3 to 2e-2 for q.bias","why":"k.bias stays at zero and the output does not depend on it, so decay has nothing to act on. Any wd exponent gives the same function."},
{"id":"down.1.blocks.*.attn.k.bias|wd|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8","why":"Decay of a function-irrelevant tensor has no effect at any depth. Both claims give the same function."},
{"id":"mid_attn.q.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.26 +- 0.04 (rms steps 2-30)","why":"Early dL/dlogit is unaligned (measured slope -0.61), giving a q gradient of n^-5/4, and the raw slope sits at B. The v.weight control is also steep (-1.23), which is why confidence is medium."},
{"id":"mid_attn.q.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.70 +- 0.03 (steps 400-600)","why":"After training dL/dlogit is Theta(1) (measured slope +0.08), so the gradient is n^-3/4. The slope matches A and is 0.5 from B, with the control at -0.91."},
{"id":"mid_attn.q.bias|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.13 +- 0.04 (rms steps 2-30)","why":"The bias gradient follows dL/dq, which is n^-5/4 while dL/dlogit is unaligned. The slope is nearer B than A but sits between the two, and steps 3-5 alone read -0.82."},
{"id":"mid_attn.q.bias|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.68 +- 0.03 (steps 400-600)","why":"Aligned dL/dlogit is Theta(1), so the bias gradient scales as n^-3/4. The measured slope is at A and 0.57 from B."},
{"id":"mid_attn.k.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.24 +- 0.04 (rms steps 2-30)","why":"k mirrors q with dL/dlogit ~ n^-1/2 over the first steps, giving n^-5/4. The raw slope sits at B, with the steep-control caveat."},
{"id":"mid_attn.k.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.71 +- 0.03 (steps 400-600)","why":"With dL/dlogit Theta(1) after training the k gradient is n^-3/4. The measured slope matches A and is 0.5 from B."},
{"id":"mid_attn.k.bias|lr|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (1e-12 to 3e-10, vs 4e-6 to 8e-5 for q.bias)","why":"Softmax cancels the per-query constant q_i.b_k exactly, so k.bias has zero gradient. A's listed exponent and B's missing one give the same function."},
{"id":"mid_attn.k.bias|lr|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (about 1.3e-11) at depth 1-8","why":"Softmax shift invariance holds at every depth. Both declarations describe the same behaviour."},
{"id":"mid_attn.k.bias|eps_init|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off from the first step at all widths","why":"The quantity eps is added to is identically zero, so no exponent is determined. Either claim leaves k.bias at zero."},
{"id":"mid_attn.k.bias|eps_init|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off at depth 1-8","why":"The gradient is zero by shift invariance at any depth. A's 0 and B's no-exponent are functionally identical."},
{"id":"mid_attn.k.bias|eps_trained|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off after 600 steps at all widths","why":"The invariance is exact and independent of training. Both claims give the same function."},
{"id":"mid_attn.k.bias|eps_trained|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off after training at depth 1-8","why":"The gradient is zero regardless of depth or training. Both claims give the same function."},
{"id":"mid_attn.k.bias|wd|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 2e-3 to 1e-2 for q.bias","why":"k.bias stays at zero and the output does not depend on it, so decay has nothing to act on. Any wd exponent gives the same function."},
{"id":"mid_attn.k.bias|wd|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8","why":"Decay of a function-irrelevant tensor has no effect at any depth. Both claims give the same function."},
{"id":"up.0.blocks.*.attn.q.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.31 +- 0.04 (rms steps 2-30)","why":"Early dL/dlogit is unaligned (measured slope -0.72), giving a q gradient of n^-5/4, and the slope sits at B. Relative to the v.weight control (-1.15) it is -0.16, which is on B's side and away from A's +0.25."},
{"id":"up.0.blocks.*.attn.q.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.74 +- 0.03 (steps 400-600)","why":"After training dL/dlogit is Theta(1) (measured slope -0.01), so the gradient is n^-3/4. The slope matches A and is 0.5 from B, with the control at -0.96."},
{"id":"up.0.blocks.*.attn.q.bias|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.19 +- 0.04 (rms steps 2-30)","why":"The bias gradient follows dL/dq, which is n^-5/4 while dL/dlogit is unaligned. The slope is at B within about one and a half standard errors and far from A."},
{"id":"up.0.blocks.*.attn.q.bias|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.72 +- 0.03 (steps 400-600)","why":"Aligned dL/dlogit is Theta(1), so the bias gradient scales as n^-3/4. The measured slope matches A and is 0.5 from B."},
{"id":"up.0.blocks.*.attn.k.weight|eps_init|width","verdict":"B","correct":"-5/4","confidence":"medium","measured":"-1.30 +- 0.04 (rms steps 2-30)","why":"k mirrors q with dL/dlogit ~ n^-1/2 over the first steps, giving n^-5/4. The slope sits at B and on B's side of the control."},
{"id":"up.0.blocks.*.attn.k.weight|eps_trained|width","verdict":"A","correct":"-3/4","confidence":"high","measured":"-0.74 +- 0.03 (steps 400-600)","why":"With dL/dlogit Theta(1) after training the k gradient is n^-3/4. The measured slope matches A and is 0.5 from B."},
{"id":"up.0.blocks.*.attn.k.bias|lr|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (1e-12 to 3e-10, vs 4e-6 to 1e-4 for q.bias)","why":"Softmax cancels the per-query constant q_i.b_k exactly, so k.bias has zero gradient. A's listed exponent and B's missing one give the same function."},
{"id":"up.0.blocks.*.attn.k.bias|lr|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off (2e-12 to 2e-11) at depth 1-8","why":"Softmax shift invariance holds at every depth. Both declarations describe the same behaviour."},
{"id":"up.0.blocks.*.attn.k.bias|eps_init|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off from the first step at all widths","why":"The quantity eps is added to is identically zero, so no exponent is determined. Either claim leaves k.bias at zero."},
{"id":"up.0.blocks.*.attn.k.bias|eps_init|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: gradient is round-off at depth 1-8","why":"The gradient is zero by shift invariance at any depth. A's -1 and B's no-exponent are functionally identical."},
{"id":"up.0.blocks.*.attn.k.bias|eps_trained|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"none","why":"Judged by derivation: softmax shift invariance is exact and independent of training, so the gradient is zero. This agrees with the measured round-off gradients in the other k.bias cells."},
{"id":"up.0.blocks.*.attn.k.bias|eps_trained|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"none","why":"Judged by derivation: the invariance holds at every depth, so no exponent is determined and none has an effect. This agrees with the measured depth-sweep round-off gradients."},
{"id":"up.0.blocks.*.attn.k.bias|wd|width","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) vs 1e-3 to 1e-2 for q.bias","why":"k.bias stays at zero and the output does not depend on it, so decay has nothing to act on. Any wd exponent gives the same function."},
{"id":"up.0.blocks.*.attn.k.bias|wd|depth","verdict":"EQUIVALENT","correct":"n/a (no effect)","confidence":"high","measured":"no slope: output change per unit k.bias perturbation is 1e-7 (round-off) at depth 1-8","why":"Decay of a function-irrelevant tensor has no effect at any depth. Both claims give the same function."}
]}
```

Scripts and raw results are in `/home/user/ref` (`exp.py`, `exp2.py`, `ana.py`, `ana2.py`, and the `res*.json` files).
