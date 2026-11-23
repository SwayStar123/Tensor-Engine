# Verdict: A (−1/2) for all three disputed cells

All three MoE eps cells along the experts axis are judged together, and the measurements support −1/2 over −1 in every case. Confidence is medium because one defensible reading gives 0 (below); −1 is not supported by any measurement.

## Derivation

Eps is added to `sqrt(v_hat)`, so the question is how the second-moment estimate of these three tensors scales with N at a fixed batch.

- **Expert tensors (`up`, `down`).** Expert e only gets gradient from slots routed to it. A slot's gradient does not depend on N: the two gate weights are renormalised to sum to one, and the expert matrices are the same size.
- **Router.** The renormalised top-2 gate is a softmax over the two selected logits, so the full-softmax normaliser cancels. Only the two selected rows of `router.weight` get gradient per token, so the router is row-sparse in the same way as the experts.
- **Sparse regime.** The batch is fixed at 20 slots, so for N ≫ 20 an expert row is active on a fraction p ∝ 1/N of steps, with an N-independent gradient g0 when active. Then `v ≈ p·g0²` and `sqrt(v) ∝ N^(-1/2)`.
- **What −1 needs.** It needs many slots per expert (B·T·k/N ≫ 1) and coherent addition of per-slot gradients, so the gradient scales with the slot count. That fails as N grows at a fixed batch, where the count falls below one.
- **What 0 would be.** Conditional on a row being active for the first time, `sqrt(v_hat)` is about g0 with no N dependence. This is the limit of N → ∞ before the step count grows.

So the family B declared (−1 to 0) is real, but its −1 end is not reached here; the stated regime (fixed batch, eps tracking the quantity it is added to) lands on −1/2.

## Measurement

Predictions before running: A predicts a slope of −1/2 for the size of `sqrt(v_hat)` against N; B predicts −1.

Setup: source model at width 32, depth 1, AdamW with eps ≈ 0, fresh random batches of 2 images (20 slots), N = 4 to 512, 5 seeds. The quantity is the RMS over all entries of `sqrt(v_hat)`, fitted log-log.

| Tensor | t=1 | t=10 | t=100 | t=1000 | t=1000, N≥128 only |
|---|---|---|---|---|---|
| `router.weight` | −0.452 ± 0.076 | −0.458 ± 0.020 | −0.481 ± 0.020 | −0.463 ± 0.033 | −0.515 ± 0.138 |
| `up` | −0.497 ± 0.018 | −0.508 ± 0.011 | −0.529 ± 0.018 | −0.543 ± 0.020 | −0.558 ± 0.112 |
| `down` | −0.492 ± 0.016 | −0.504 ± 0.011 | −0.532 ± 0.017 | −0.553 ± 0.019 | −0.562 ± 0.098 |

Supporting checks:

- **Per-step gradient on active rows.** Slopes are −0.12 to +0.01, mostly within 2 se of zero. This confirms g0 does not depend on N and that the scaling comes from how often a row is active.
- **Restricted to rows that were ever active.** `sqrt(v_hat)` slopes are about 0 at t=1 (−0.04 to +0.01) and drift to −0.28 to −0.37 by t=1000. This is the pre-asymptotic crossover from the "0" reading toward −1/2; it does not reach −1/2 because many experts are never selected.
- **Large batch (256 images, 2560 slots, N = 4 to 64, 4 seeds).** Even here the slopes are −0.50 to −0.62 at t=1 and −0.45 to −0.56 at t=100, not −1. Per-slot gradients add incoherently in this run (it uses random labels, so strong alignment was not tested).

One thing to flag: the case assumes balanced routing, but routing was not balanced in these runs. At N = 512 only about 23% of experts were ever selected in 1000 steps at batch 2. This changes prefactors, not the fitted all-entry slope.

## Per-cell verdicts

- **`blocks.*.moe.router.weight|eps|experts`: A.** Measured −0.46 ± 0.03, about 1 se from −1/2 and more than 15 se from −1.
- **`blocks.*.moe.up|eps|experts`: A.** Measured −0.54 ± 0.02, about 2 se from −1/2 and more than 20 se from −1.
- **`blocks.*.moe.down|eps|experts`: A.** Measured −0.55 ± 0.02, about 3 se from −1/2 and more than 20 se from −1.

B's declaration of a family is correct, and B itself named −1/2 as the steady-state member; its chosen member, −1, is the one that is wrong. The agreed context cells (lr and wd exponent 0 on experts) are consistent with −1/2. The router's width eps cell is refereed separately and does not affect this axis.

```json
{"cells": [
 {"id": "blocks.*.moe.router.weight|eps|experts", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "-0.463 +- 0.033 (t=1000, N=4..512); -0.45 to -0.48 at t=1..100; large-batch check -0.50 +- 0.04", "why": "Only the two selected router rows get gradient per token (the renormalised top-2 gate cancels the full-softmax normaliser), so each row is active on a ~1/N fraction of steps with an N-independent gradient, giving sqrt(v) ~ N^-1/2. The -1 member needs many coherently adding slots per expert, which fails at fixed batch and was not seen even with 2560 slots; exponent 0 is defensible only for a first-activation, fixed-step reading."},
 {"id": "blocks.*.moe.up|eps|experts", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "-0.543 +- 0.020 (t=1000, N=4..512); -0.50 to -0.53 at t=1..100; large-batch check -0.58 +- 0.03", "why": "An expert's slice gets an N-independent gradient (measured active-row slope about 0) on a ~1/N fraction of steps, so the second-moment RMS scales as N^-1/2. The measured slope is about 2 se from -1/2 and more than 20 se from -1, and B's own family lists -1/2 as the steady-state member."},
 {"id": "blocks.*.moe.down|eps|experts", "verdict": "A", "correct": "-1/2", "confidence": "medium", "measured": "-0.553 +- 0.019 (t=1000, N=4..512); -0.49 to -0.53 at t=1..100; large-batch check -0.62 +- 0.03", "why": "Same sparse-activation mechanism as moe.up: N-independent per-slot gradient, activation frequency ~1/N, so sqrt(v) ~ N^-1/2. The measured slope is about 3 se from -1/2 and more than 20 se from -1 at every step count and in the large-batch check."}
]}
```