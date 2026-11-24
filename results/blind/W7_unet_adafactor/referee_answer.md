All 24 cells come out **EQUIVALENT**: the measurements confirm the zero-gradient premise both sides share, and cannot separate A from B because the two claims predict the same thing.

## Derivation (same for all three groups)

In `AttentionBlock`, the logit for query i and key j within a head is `q_i · (W_k x_j + b_k) / sqrt(head_dim)`. The `k.bias` term contributes `q_i · b_k / sqrt(head_dim)`, which is the same for every key j. Softmax over j is invariant to a per-query constant, and `k` is used nowhere else (values come from `v`). So:

- The model function does not depend on `k.bias` at all, for any value of it, at any width or depth, before or after training.
- Its gradient is identically zero, so it stays at its zero init. `m = 0`, `U = 0 / sqrt(eps) = 0`, and decay of an exactly-zero tensor is zero.
- No stability, maximal-update, eps or weight-decay criterion constrains its lr, eps or wd. Every exponent is a free (degenerate) direction.

A's choice ("copy q.bias, it has no effect") and B's choice ("n/a, untrained") are two labels for the same function-space behaviour. The symmetry is the softmax shift invariance `logits_ij -> logits_ij + c_i`, which is exactly the orbit that `k.bias` generates. The linked context cells (q/k weights and `q.bias`) are identical on both sides, so nothing is traded against another cell.

## Predictions before measuring

Both claims predict the same three things:

- the `k.bias` gradient is at floating-point rounding level, not a power law in n or L;
- an O(1) displacement of `k.bias` changes the output only at rounding level;
- one Adafactor step on `k.bias` with A's coefficients changes the output only at rounding level.

A real, size-dependent gradient would refute both sides. Nothing measurable distinguishes A from B.

## Measurement

Setup: the source model with the context init exponent of -3/4 on q/k weights, 10 Adam steps to leave the zero-init point, then a fresh batch. Widths 16/32/64/128 at depth 1 and depths 1/2/4 at width 32, 3 seeds each, in float32 and float64. For repeated sequences I measured block 0. Figures are RMS values, geometric mean over seeds; "A-step" is one Adafactor step (t = 1) with A's exponents on base lr 1e-2 and base eps 1e-30.

Ranges across all three groups and all sizes:

| quantity | k.bias, float32 | k.bias, float64 | q.bias (reference, both dtypes) |
|---|---|---|---|
| gradient RMS | 2e-12 to 1.5e-11 | 4e-21 to 4e-20 | 1e-5 to 1.6e-4 |
| relative output change from bias + N(0,1) | 1.1e-7 to 1.9e-7 | 2.7e-16 to 3.4e-16 | 1.8e-3 to 2e-2 |
| relative output change per unit lr, one A-step | 1.2e-5 to 2.5e-5 | 2.4e-14 to 4.6e-14 | 7e-3 to 2e-1 |

The `k.bias` gradient is about 1e-7 of the `q.bias` gradient in float32 and about 1e-15 in float64. It tracks machine epsilon, so it is rounding noise and not signal.

Fitted log-log slopes of the `k.bias` gradient RMS (float32 / float64), a noise floor rather than an exponent:

| group | width slope | depth slope |
|---|---|---|
| `down.1.blocks.*.attn` | +0.01 ± 0.38 / +0.20 ± 0.38 | -0.41 ± 0.14 / -0.10 ± 0.11 |
| `mid_attn` | -0.25 ± 0.33 / +0.15 ± 0.20 | -0.24 ± 0.20 / -0.30 ± 0.13 |
| `up.0.blocks.*.attn` | -0.41 ± 0.24 / +0.38 ± 0.34 | -0.54 ± 0.15 / -0.43 ± 0.11 |

The output change from an O(1) displacement of `k.bias` has slope +0.02 to +0.13 (se 0.02 to 0.10) on both axes, flat at the rounding floor.

One qualification to A's wording: in float32 the gradient is not literally zero. With a tiny eps, `g / sqrt(g² + eps)` normalises the rounding noise to RMS(U) = 1.00, so under A's settings `k.bias` actually random-walks at rate lr (after the 10 Adam steps it had already reached about 1e-6). That is harmless, because the function is invariant to the value of `k.bias`. In float64 with the same eps, U is 0. So "no effect" is right in function space on both sides, even though "the parameter never moves" is only true in exact arithmetic.

## Verdict

**EQUIVALENT** for all 24 cells, judged as three linked groups. The exponents are undetermined; the family is "any exponent". Under "no extra multipliers", either A's copy of `q.bias` or dropping the parameter from the optimizer is an acceptable member. A's values are defensible as a default but are not "correct" in any measurable sense, and B's n/a is the more literal statement.

```json
{"cells": [
{"id": "down.1.blocks.*.attn.k.bias:lr:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. q.bias's -1/4)", "confidence": "high", "measured": "k.bias grad RMS slope +0.01 +- 0.38 (f32), +0.20 +- 0.38 (f64); rounding floor, ~1e-7 (f32) / ~1e-15 (f64) of q.bias grad", "why": "k.bias adds a per-query constant to the attention logits, which softmax cancels, so its gradient is zero and the function is independent of it. A's copied value and B's n/a give identical function-space behaviour; the measurement confirms the shared premise and cannot separate them."},
{"id": "down.1.blocks.*.attn.k.bias:lr:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "k.bias grad RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor", "why": "Softmax shift invariance makes k.bias a null direction at every depth. Both claims predict no effect of lr, and the A-step output change per unit lr is ~1e-5 (f32) / ~3e-14 (f64), i.e. rounding."},
{"id": "down.1.blocks.*.attn.k.bias:eps_init:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -5/2)", "confidence": "high", "measured": "quantity eps is added to (g^2) is rounding noise: g RMS 3e-12..1.5e-11 (f32), 6e-21..4e-20 (f64), slope +0.01 +- 0.38 / +0.20 +- 0.38", "why": "The squared gradient eps is added to is identically zero in exact arithmetic, so no ratio can be held fixed and eps has no functional effect. A's copy of q.bias and B's n/a are the same behaviour."},
{"id": "down.1.blocks.*.attn.k.bias:eps_init:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -2)", "confidence": "high", "measured": "g RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor", "why": "Zero gradient by softmax shift invariance means eps is added to zero at every depth. Either labelling leaves the function unchanged."},
{"id": "down.1.blocks.*.attn.k.bias:eps_trained:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -3/2)", "confidence": "high", "measured": "after 10 training steps g RMS slope +0.01 +- 0.38 (f32), +0.20 +- 0.38 (f64); rounding floor", "why": "The invariance is exact for any parameter values, so the gradient is still zero after training and the trained reading is as degenerate as the init one. A's value is an arbitrary but harmless member of the free family."},
{"id": "down.1.blocks.*.attn.k.bias:eps_trained:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -2)", "confidence": "high", "measured": "g RMS slope -0.41 +- 0.14 (f32), -0.10 +- 0.11 (f64); rounding floor", "why": "Gradient remains zero after training at all depths, so eps cannot matter. Both sides describe the same function."},
{"id": "down.1.blocks.*.attn.k.bias:wd:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 1/4)", "confidence": "high", "measured": "output change from k.bias + N(0,1): 1.1e-7..1.9e-7 relative (f32), ~3e-16 (f64), slope +0.11 +- 0.10 / +0.04 +- 0.04; q.bias reference ~1e-2", "why": "Decay acts on a zero-initialised tensor whose value never affects the output, so criterion 5 is inapplicable (both the decay effect and the update effect are zero). Any wd, or none, gives the same function."},
{"id": "down.1.blocks.*.attn.k.bias:wd:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "output change from k.bias + N(0,1): slope +0.05 +- 0.03 (f32), +0.08 +- 0.03 (f64), at rounding floor", "why": "The output is invariant to k.bias at every depth, so decay of it has no effect to balance. A and B coincide in function space."},
{"id": "mid_attn.k.bias:lr:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -1/4)", "confidence": "high", "measured": "k.bias grad RMS slope -0.25 +- 0.33 (f32), +0.15 +- 0.20 (f64); rounding floor, ~1e-7 / ~1e-15 of q.bias grad", "why": "k.bias only shifts each query's logits by a key-independent constant, which softmax removes, so its gradient is zero. A's copied lr and B's n/a have identical effect, namely none."},
{"id": "mid_attn.k.bias:lr:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "k.bias grad RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor", "why": "The null direction is independent of depth. The A-step output change per unit lr is at rounding level (~1e-5 f32, ~3e-14 f64), as both claims predict."},
{"id": "mid_attn.k.bias:eps_init:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -5/2)", "confidence": "high", "measured": "g RMS 2e-12..9e-12 (f32), 6e-21..1.4e-20 (f64), slope -0.25 +- 0.33 / +0.15 +- 0.20", "why": "eps is added to a squared gradient that is exactly zero in exact arithmetic, so there is no scale to track. Both declarations amount to the same behaviour."},
{"id": "mid_attn.k.bias:eps_init:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "g RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor", "why": "Zero gradient at every depth leaves eps unconstrained. A's value is a harmless pick from the free family and B's n/a is the literal statement."},
{"id": "mid_attn.k.bias:eps_trained:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -3/2)", "confidence": "high", "measured": "after 10 training steps g RMS slope -0.25 +- 0.33 (f32), +0.15 +- 0.20 (f64); rounding floor", "why": "Softmax shift invariance holds for trained weights too, so the gradient stays zero. The trained-regime eps is as undetermined as the init one and both sides agree in function space."},
{"id": "mid_attn.k.bias:eps_trained:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "g RMS slope -0.24 +- 0.20 (f32), -0.30 +- 0.13 (f64); rounding floor", "why": "The gradient is zero after training at every depth. No eps choice changes the function."},
{"id": "mid_attn.k.bias:wd:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 1/4)", "confidence": "high", "measured": "output change from k.bias + N(0,1): 1.1e-7..1.8e-7 (f32), ~3e-16 (f64), slope +0.09 +- 0.10 / +0.02 +- 0.04; q.bias reference ~5e-3", "why": "The output does not depend on k.bias, so decaying it (from zero) does nothing and criterion 5 is inapplicable. A's value and B's n/a are the same behaviour."},
{"id": "mid_attn.k.bias:wd:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "output change from k.bias + N(0,1): slope +0.06 +- 0.02 (f32), +0.13 +- 0.04 (f64), at rounding floor", "why": "Function invariance to k.bias holds at all depths. Decay has no effect under either side's declaration."},
{"id": "up.0.blocks.*.attn.k.bias:lr:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -1/4)", "confidence": "high", "measured": "k.bias grad RMS slope -0.41 +- 0.24 (f32), +0.38 +- 0.34 (f64); rounding floor, ~1e-7 / ~1e-15 of q.bias grad", "why": "k.bias contributes a key-independent logit shift that softmax cancels, so its gradient is zero and lr is irrelevant. A and B give the same function."},
{"id": "up.0.blocks.*.attn.k.bias:lr:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "k.bias grad RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor (tracks the overall gradient scale, magnitude 3e-12 / 5e-21)", "why": "The apparent slope is rounding noise scaling with the overall gradient magnitude, 7 to 15 orders below q.bias depending on dtype. Both claims predict no functional effect and that is what is seen."},
{"id": "up.0.blocks.*.attn.k.bias:eps_init:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -5/2)", "confidence": "high", "measured": "g RMS 3e-12..9e-12 (f32), 7e-21..3e-20 (f64), slope -0.41 +- 0.24 / +0.38 +- 0.34", "why": "The quantity eps is added to is identically zero in exact arithmetic. Any eps, including A's copy of q.bias, leaves the function unchanged, the same as B's n/a."},
{"id": "up.0.blocks.*.attn.k.bias:eps_init:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -2)", "confidence": "high", "measured": "g RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor", "why": "Zero gradient by softmax shift invariance at every depth means eps is unconstrained. The two declarations are the same behaviour."},
{"id": "up.0.blocks.*.attn.k.bias:eps_trained:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -3/2)", "confidence": "high", "measured": "after 10 training steps g RMS slope -0.41 +- 0.24 (f32), +0.38 +- 0.34 (f64); rounding floor", "why": "The invariance is exact for trained weights, so the gradient remains zero. The trained eps reading is degenerate and both sides coincide."},
{"id": "up.0.blocks.*.attn.k.bias:eps_trained:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. -2)", "confidence": "high", "measured": "g RMS slope -0.54 +- 0.15 (f32), -0.43 +- 0.11 (f64); rounding floor", "why": "The gradient stays zero after training at every depth. No eps exponent has a functional consequence."},
{"id": "up.0.blocks.*.attn.k.bias:wd:width", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 1/4)", "confidence": "high", "measured": "output change from k.bias + N(0,1): 1.1e-7..1.7e-7 (f32), ~3e-16 (f64), slope +0.03 +- 0.09 / +0.02 +- 0.04; q.bias reference ~1e-2", "why": "The output is invariant to k.bias, so its decay has no effect and criterion 5 is inapplicable. A's value and B's n/a are functionally identical."},
{"id": "up.0.blocks.*.attn.k.bias:wd:depth", "verdict": "EQUIVALENT", "correct": "n/a (undetermined; any exponent, e.g. 0)", "confidence": "high", "measured": "output change from k.bias + N(0,1): slope +0.06 +- 0.03 (f32), +0.10 +- 0.04 (f64), at rounding floor", "why": "Function invariance to k.bias holds at all depths. Decay is a no-op under either declaration."}
]}
```

The script and raw output are at `/tmp/claude-0/-home-user/fb1b5f73-1908-504e-aaca-cab821a93a50/scratchpad/ref/exp.py` and `/tmp/claude-0/-home-user/fb1b5f73-1908-504e-aaca-cab821a93a50/scratchpad/ref/out.txt`.