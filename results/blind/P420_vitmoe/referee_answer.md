# Referee report: `vitmoe` disputed cells

All disputed cells reduce to two questions: which gradient scale eps should track (init-time or trained), and how to label a parameter with exactly zero gradient. My verdicts are CONVENTION (text favours B) for the four eps cells and EQUIVALENT for the nine `k.bias` cells.

**Setup for measurements.** I used the given source at depth 1, experts 4, widths 64–1024, batch of 2 images, AdamW with eps ≈ 0 and wd 0. Parameters with agreed cells used those exponents (q/k init −3/4, lr −5/4; router init −1, lr −1). The rest used my own standard choices: v/proj/up/down init −1/2, lr −1; head init −1, lr −1; everything else lr 0. I measured RMS gradient per tensor (the quantity `sqrt(v)` tracks) at init and after t steps, and fitted log-log slopes in width.

## Group 1a — q.weight, q.bias, k.weight eps vs width (A −5/4, B −3/4)

**Derivation.** The gradient entry of `q.weight` is (dL/dq_i)·x_j with x_j = Θ(1), and dL/dq_i = Σ_s g_ts·k_s,i/√(n/2), where g_ts = dL/d(attention logit).

- Both sides agree on a = 1/4, so k coordinates are n^-1/4 and dL/dq_i ~ n^-3/4 · g.
- g_ts = ⟨δ_t, proj(v_s − v̄)⟩, with δ having n coordinates of size 1/n and the other vector Θ(1) coordinates.
- At init the two are independent, so g ~ n^-1/2 and the gradient is n^-5/4. This is A.
- Once the head has taken a step it is aligned with the stream, so g = Θ(1) and the gradient is n^-3/4. This is B.
- `q.bias` has the same scale as `q.weight` (x_j = Θ(1)), and `k.weight` is symmetric at a = 1/4.

So A is the init-time gradient scale and B is the trained (aligned) scale. B's values are consistent with its declared family (−1+a and −1/2−a both give −3/4 at a = 1/4).

**Predictions before measuring.** A: raw slope −1.25, or −0.25 relative to `v.weight` (whose gradient is n^-1 in both regimes). B: −0.75 raw, +0.25 relative.

**Measured** (base lr 0.003, 12 seeds, 5 widths):

| tensor | step | raw slope | slope relative to `v.weight` |
|---|---|---|---|
| q.weight | 0 (init) | −1.235 ± 0.036 | −0.214 ± 0.035 |
| q.weight | 1 | −0.988 ± 0.054 | +0.031 ± 0.048 |
| q.weight | 3 | −0.973 ± 0.063 | +0.135 ± 0.050 |
| q.weight | 5 | −1.078 ± 0.069 | +0.107 ± 0.045 |
| q.weight | 8 | −1.124 ± 0.070 | +0.004 ± 0.047 |
| k.weight | 0 (init) | −1.240 ± 0.037 | −0.219 ± 0.035 |
| k.weight | 1–8 | −1.02 to −1.16 | −0.03 to +0.09 |
| q.bias | all | identical to q.weight within 0.001 | |

- At init the slope matches A.
- From the first step on, the slope leaves A's value by 5–7 standard errors but does not reach B's. It sits roughly halfway, at about n^-1.
- A first run at base lr 0.01 with 6 seeds gave relative slopes of +0.22 ± 0.12 at step 1, then +0.12, +0.18 and +0.01 at steps 2, 5 and 10 (differences of the raw q.weight and v.weight slopes; standard errors of roughly 0.1–0.2).
- The in-between value is consistent with a mix of the aligned Θ(1) term and the random n^-1/2 term at these widths, but I did not confirm that. The trained-regime measurement supports B's direction and does not confirm the −3/4 value.

**Verdict: CONVENTION, text favours B.** A's reading is eps relative to the gradient at initialisation; B's is eps relative to the gradient in the trained, aligned regime. The task text asks for worst-case alignment and "after any fixed number of steps", and Adam's second moment is dominated by the larger post-alignment gradients from step 2 onward. Under A, eps/|g| drifts to zero like n^-1/2 for all but the first step; under B, only the first step is over-damped.

## Group 1b — k.bias lr / eps / wd, all axes (A "n/a", B chosen member)

**Derivation.** Adding b to every key in a head shifts each query's logits by q_t·b/√d, constant over keys, so it cancels in the softmax. The gradient is exactly zero. The bias starts at zero, so decay does nothing either. Both sides state this; A labels the cells "not applicable" and B says "any exponent is admissible" and lists a member.

**Measured.** The largest RMS gradient of `k.bias` over all widths, seeds and steps was 1.8e-8, against 1e-3 to 1e-2 for `q.bias`. That is float rounding noise.

One practical note: because the gradient is rounding noise rather than a literal 0.0, Adam with a tiny eps can turn it into lr-sized random steps. This is harmless, because the shift symmetry makes the function independent of `k.bias`, and it holds under either side's labelling.

**Verdict: EQUIVALENT** for all nine cells. The symmetry is the per-head key shift cancelling in the softmax; no exponent on this tensor changes the function. B's member mirrors `q.bias` and is consistent with its family.

## Group 2 — router.weight eps vs width (A −1/2, B 0)

**Derivation.** The gradient entry is (dL/d router-logit_e)·x_j with x_j = Θ(1). The logit gradient is the gate derivative (O(1)) times ⟨δ, expert-output difference⟩, again n coordinates of size 1/n against Θ(1).

- At init this is n^-1/2 (A).
- Once aligned it is Θ(1) (B).

This is the same split as Group 1a, and each side is internally consistent across the two groups.

**Predictions.** A: raw slope −0.5, +0.5 relative to `v.weight`. B: 0 raw, +1 relative.

**Measured** (same runs):

| step | raw slope | slope relative to `v.weight` |
|---|---|---|
| 0 (init) | −0.412 ± 0.077 | +0.609 ± 0.074 |
| 1 | −0.127 ± 0.120 | +0.892 ± 0.104 |
| 2 | −0.096 ± 0.120 | +0.983 ± 0.095 |
| 3 | −0.165 ± 0.164 | +0.943 ± 0.129 |
| 5 | −0.401 ± 0.137 | +0.783 ± 0.108 |
| 8 | −0.111 ± 0.116 | +1.017 ± 0.096 |

Init matches A; after training the relative slope is consistent with B's +1 at most steps (step 5 is low and noisy).

**Verdict: CONVENTION, text favours B**, for the same reason as Group 1a.

The experts exponent of router eps (A −1/2, B −1) was listed as context inside B's declared open family; I did not judge or measure it.

```json
{"cells": [
 {"id": "blocks.*.attn.q.weight|eps|width", "verdict": "CONVENTION", "correct": "-3/4 (trained/aligned gradient); -5/4 only for the init-time gradient", "confidence": "medium", "measured": "init -1.235 +- 0.036 (A); steps 1-8 -0.97 to -1.12 +- 0.06, relative to v.weight +0.00 to +0.14 +- 0.05 (between A and B, pre-asymptotic)", "why": "A scales eps with the gradient at init, where the attention-logit gradient is n^-1/2; B scales it with the aligned gradient, where it is Theta(1). The text's worst-case-alignment and after-any-fixed-number-of-steps wording favours B, but the trained slope only moved halfway to B's value at these widths."},
 {"id": "blocks.*.attn.q.bias|eps|width", "verdict": "CONVENTION", "correct": "-3/4 (trained/aligned gradient); -5/4 only for the init-time gradient", "confidence": "medium", "measured": "init -1.235 +- 0.036; steps 1-8 -0.97 to -1.13 +- 0.06 (identical to q.weight)", "why": "The q.bias gradient is dL/dq, the same scale as q.weight's entries because the inputs are Theta(1). Same init-versus-trained split as q.weight, with the text favouring B."},
 {"id": "blocks.*.attn.k.weight|eps|width", "verdict": "CONVENTION", "correct": "-3/4 (trained/aligned gradient); -5/4 only for the init-time gradient", "confidence": "medium", "measured": "init -1.240 +- 0.037; steps 1-8 -1.02 to -1.16 +- 0.06, relative to v.weight -0.03 to +0.09 +- 0.05", "why": "At a = 1/4 k.weight is symmetric to q.weight, so the gradient is n^-5/4 at init and n^-3/4 once aligned. Init-time versus trained reading; the text favours the trained one (B)."},
 {"id": "blocks.*.attn.k.bias|lr|width", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "max RMS grad 1.8e-8 (float noise) vs 1e-3 to 1e-2 for q.bias", "why": "A per-head shift of all keys cancels in the softmax, so the gradient is exactly zero and the function does not depend on k.bias. 'Not applicable' and 'any exponent, member listed' describe the same behaviour."},
 {"id": "blocks.*.attn.k.bias|lr|depth", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Same key-shift symmetry gives zero gradient regardless of depth. Both labels describe the same function."},
 {"id": "blocks.*.attn.k.bias|lr|experts", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Same key-shift symmetry gives zero gradient regardless of expert count. Both labels describe the same function."},
 {"id": "blocks.*.attn.k.bias|eps|width", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "max RMS grad 1.8e-8 (float noise)", "why": "eps is added to a second moment that is analytically zero, so no ratio exists to preserve. Any value leaves the function unchanged because of the key-shift symmetry."},
 {"id": "blocks.*.attn.k.bias|eps|depth", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Zero gradient by the key-shift symmetry, so eps has nothing to be compared with. Both labels describe the same function."},
 {"id": "blocks.*.attn.k.bias|eps|experts", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Zero gradient by the key-shift symmetry, so eps has nothing to be compared with. Both labels describe the same function."},
 {"id": "blocks.*.attn.k.bias|wd|width", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "The parameter is zero-initialised and gets no gradient, so decay acts on zero. Even if rounding noise moves it, the function is invariant to it."},
 {"id": "blocks.*.attn.k.bias|wd|depth", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Decay acts on a zero-initialised, zero-gradient tensor. The key-shift symmetry makes any exponent function-equivalent."},
 {"id": "blocks.*.attn.k.bias|wd|experts", "verdict": "EQUIVALENT", "correct": "n/a (any)", "confidence": "high", "measured": "none (width run: grad is float noise)", "why": "Decay acts on a zero-initialised, zero-gradient tensor. The key-shift symmetry makes any exponent function-equivalent."},
 {"id": "blocks.*.moe.router.weight|eps|width", "verdict": "CONVENTION", "correct": "0 (trained/aligned gradient); -1/2 only for the init-time gradient", "confidence": "medium", "measured": "init -0.412 +- 0.077 (A); steps 1-8 -0.10 to -0.40 +- 0.12-0.16, relative to v.weight +0.78 to +1.02 +- 0.10-0.13 (B predicts +1)", "why": "The router-logit gradient is an inner product of the 1/n backward signal with Theta(1) expert outputs: n^-1/2 at init (A), Theta(1) once the head is aligned (B). The text's trained/worst-case-alignment wording favours B, and the post-training slopes are consistent with B at most steps."}
]}
```