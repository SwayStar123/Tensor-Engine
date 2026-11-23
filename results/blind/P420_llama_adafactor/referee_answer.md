# Verdict for linked group 1 (`q`/`k` eps, width): **A (−3/2)**, medium confidence

The quantity eps is added to (G²) has no single width exponent for these two tensors: it is n^(−5/2) at initialisation and moves to about n^(−3/2) once training aligns the value/output path. A's declared family is exactly right, and its pick (−3/2) is the one the stated regime supports; B's −5/2 is the initialisation-only value.

## Derivation

Take the agreed context cells: q/k init std ∝ n^(−3/4), lr ∝ n^(−5/4), head dimension d = n/4, attention scale d^(−1/2).

- **Scale of q and k coordinates.** The normed input x has Θ(1) coordinates, so q and k coordinates are n^(−3/4)·√n = n^(−1/4).
- **Gradient shape.** G_q = Σ_tokens (∂L/∂q) ⊗ x over 64 tokens (fixed), so G entries have the scale of ∂L/∂q coordinates. The same holds for k by symmetry.
- **Chain to the attention logit.** ∂L/∂q = (∂L/∂logit) · k · d^(−1/2), which is (∂L/∂logit) · n^(−1/4) · n^(−1/2).
- **The logit gradient is where the two claims split.** ∂L/∂logit_ij ∝ a_ij (v_j − ȳ_i)·(∂L/∂y_i), with ∂L/∂y = Oᵀ ∂L/∂out. Stream gradients are Θ(1/n) per coordinate and v coordinates are Θ(1), summed over d coordinates.
  - At init, Oᵀ∂L/∂out is independent of v, so the sum is a random walk: √d/n = n^(−1/2). Then G ~ n^(−5/4) and **G² ~ n^(−5/2)** (B).
  - After one maximal-update step on `o` (or `v`), ΔOᵀ ∂L/∂out gains a component along y of size Θ(1/n) per coordinate, coherent with v. The sum becomes d/n = Θ(1). Then G ~ n^(−3/4) and **G² ~ n^(−3/2)** (A).
- **Factoring does not change this.** V = r cᵀ / Σr has the scale of mean(G² + eps), so eps is compared with the per-entry G².
- **Depth.** Each block's gradient carries 1/L, giving the agreed −2 in either reading.

## Why A rather than CONVENTION

The regime is defined "at initialisation and after any fixed number of steps" under "worst-case alignment (after training, queries align with keys…)". The agreed lr (−5/4) and wd (5/4) cells for q/k are already aligned-regime values.

- **Under B**, eps/G² falls like n^(−1) for every step after the first few. Eps silently switches off at large width, which violates criterion 4 for essentially all of training.
- **Under A**, eps/G² is too large by a factor n only during the transient before `o`/`v` align. That transient damps the first q/k updates, but it cannot prevent the alignment, because the alignment is driven by `o` and `v`, not by q/k.

B is the correct answer only to "what is the gradient scale at step 0". That reading is defensible, which is why confidence is medium rather than high.

## Measurement

Predictions fixed before running: the slope of log mean(G²) against log n should be −2.5 under B and −1.5 under A, at whichever stage each claim describes.

Setup: the given source at depth 1, widths 32 to 1024 (six sizes), 5 seeds, the specified Adafactor with eps ≈ 0 so G² is unperturbed. The q/k rules are the agreed ones; the remaining rules are my assumption of the usual maximal-update ones (embedding 0/0, hidden −1/2/−1, head −1/−1, gains lr 0). The task is "predict the previous token" on fresh batches, so attention is needed. The standard error is taken across per-seed slopes.

| steps trained | O(1) base std, q | O(1) base std, k | same, n ≥ 128 (q) | base std 0.02, q | base std 0.02, k |
|---|---|---|---|---|---|
| 0 | −2.50 ± 0.02 | −2.52 ± 0.02 | −2.54 ± 0.03 | −2.50 ± 0.03 | −2.51 ± 0.03 |
| 5 | −2.11 ± 0.04 | −2.13 ± 0.04 | −2.03 ± 0.08 | −2.07 ± 0.10 | −2.15 ± 0.08 |
| 10 | −1.78 ± 0.04 | −1.80 ± 0.03 | −1.72 ± 0.03 | −1.90 ± 0.10 | −1.92 ± 0.06 |
| 20 | −1.34 ± 0.05 | −1.35 ± 0.03 | −1.49 ± 0.06 | −1.53 ± 0.10 | −1.48 ± 0.08 |
| 30 | −0.95 ± 0.01 | −0.93 ± 0.03 | −1.16 ± 0.02 | −1.50 ± 0.04 | −1.54 ± 0.09 |
| 60 | −0.83 ± 0.02 | −0.83 ± 0.02 | −1.09 ± 0.07 | −1.18 ± 0.05 | −1.22 ± 0.04 |

What the numbers do and do not show:

- **Init:** −2.5 to within error in both runs, exactly B's value and the init member of A's family.
- **After training:** the slope leaves −2.5 within a few steps and passes through −1.5 around step 20–30. B's exponent is clearly not the trained scale.
- **Does not plateau cleanly at −3/2:** by step 60 it is shallower (−0.8 to −1.2). By then the loss has fallen from 4.16 to 2.0–3.1 at n = 1024, so I read this as loss-level and finite-width effects rather than a different exponent, but I did not separate those. The measurement supports "trained is much shallower than −5/2, near −3/2"; it does not pin −3/2 to the precision the init slope is pinned.

The scripts are in `/tmp/claude-0/-home-user/1517e476-85d2-5a20-a85d-882208979c9e/scratchpad/` (`model.py`, `exp.py`).

```json
{"cells": [
  {"id": "blocks.*.attn.q.weight|eps|width", "verdict": "A", "correct": "-3/2", "confidence": "medium",
   "measured": "G^2 slope -2.50 +- 0.02 at init; -1.34 +- 0.05 (all n) / -1.49 +- 0.06 (n>=128) after 20 steps, -1.53 +- 0.10 with base std 0.02; drifts to about -0.8..-1.2 by 60 steps (not a clean plateau)",
   "why": "G_q = (dL/dlogit) k d^-1/2 x and dL/dlogit goes from n^-1/2 at init (O^T dL/dout uncorrelated with v) to Theta(1) once o/v take one aligned step, so G^2 moves from n^-5/2 to n^-3/2. The regime is defined after training under worst-case alignment, where B's eps would vanish relative to G^2 like 1/n, so A's trained member is right and B's value is only the step-0 scale."},
  {"id": "blocks.*.attn.k.weight|eps|width", "verdict": "A", "correct": "-3/2", "confidence": "medium",
   "measured": "G^2 slope -2.52 +- 0.02 at init; -1.35 +- 0.03 (all n) / -1.47 +- 0.05 (n>=128) after 20 steps, -1.48 +- 0.08 with base std 0.02; drifts to about -0.8..-1.2 by 60 steps (not a clean plateau)",
   "why": "Symmetric to q: G_k = (dL/dlogit) q d^-1/2 x with the same init-versus-aligned factor sqrt(d) in dL/dlogit, giving n^-5/2 at init and n^-3/2 trained. Judged jointly with q, A's declared family is correct and its chosen member matches the aligned regime the lr and wd cells already use."}
]}
```
