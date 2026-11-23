## Linked group 1: `q.weight|eps|width` and `k.weight|eps|width`

**Verdict: A (+1/4) for both cells.** B's −1/4 is the scale of the gradient at initialisation only; after a few steps the quantity eps is added to grows like n^(+1/4).

### Derivation

Write x̂ for the RMSNorm output (coordinates Θ(1), norm n^(1/2)). With the agreed init n^(−3/4), q and k coordinates are n^(−1/4).

1. **Gradient form.** G_q = Σ_tokens δ_q x̂ᵀ, with δ_q = attn_scale · Σ_j (∂L/∂logit_j) · k_j. The same holds for G_k with q in place of k.
2. **Score gradient.** ∂L/∂logit_j = p_j (v_j − v̄) · ∂L/∂y, a sum over n/4 coordinates, with v coordinates Θ(1) and ∂L/∂y = oᵀ ∂L/∂x coordinates n^(−1).
   - At init, o is independent of v, so the sum is a CLT sum: n^(1/2) · n^(−1) = n^(−1/2).
   - After training, o's own update adds a component of oᵀ ∂L/∂x along y (the attention-weighted v's) of the same n^(−1) coordinate size. The sum becomes an LLN sum: n · n^(−1) = Θ(1). This is the standard worst-case alignment the regime prescribes.
3. **Singular value.** The rank is fixed (at most 64), so a typical singular value is ‖δ_q‖ · ‖x̂‖ = n^(1/2) · (n^(−1/2) · ∂L/∂logit · n^(−1/4)) · n^(1/2).
   - At init: n^(−1/4).
   - Trained: n^(+1/4).
4. **What eps sees.** Under the given premises (gradient diagonal in Q_L, Q_R, flat spectrum), sqrt(v̂) in the rotated basis is that singular value. The EMA is dominated by the larger aligned gradients within a few steps, so a fixed eps ratio "after any fixed number of steps" needs eps ∝ n^(+1/4).
5. **Consistency with the agreed cells.** lr −1/4 gives Δq coordinates of lr · Θ(1) = n^(−1/4), and wd +1/4 balances that, both in the aligned regime. A's split family also checks out: the q singular value is n^(1/2) · (k coordinate scale) = n^(a), which is +1/4 at the symmetric a = 1/4 that the agreed init and lr cells fix.

A's declaration that the exponent runs from −1/4 (init) to +1/4 (trained) is accurate. B's "nothing open" at −1/4 is the init-time value, which the regime's alignment clause does not select.

### Measurement

Predictions before running: B predicts a slope of −1/4 for the typical singular value of G_q and G_k at all times; A predicts +1/4 once trained. My derivation predicts −1/4 at step 1 and +1/4 after a few steps.

Setup: the source model at depth 1, widths 64, 128, 256, 512, 4 seeds each, 20 steps of SOAP as specified on a copy task. The quantity is ‖G‖_F / √64, fitted log-log against width.

- **Companion rules:** I had to supply scaling rules for the other parameters myself (standard mu-P choices), since only the q/k cells were given.
- **Neutral eps:** eps was set to 10⁻³ of each parameter's current gradient scale, so the optimizer favours neither claim.
- **Base constants:** the main run uses O(1)-regime base constants (base std 1/√32, base lr 0.02) rather than the source's 0.02.

| step | G_q slope ± se | G_k slope ± se |
|---|---|---|
| 1 (init) | −0.231 ± 0.030 | −0.233 ± 0.032 |
| 5 | +0.365 ± 0.145 | +0.091 ± 0.123 |
| 10 | +0.385 ± 0.233 | +0.204 ± 0.260 |
| 20 | +0.351 ± 0.102 | +0.287 ± 0.140 |

- **Init:** the slope is −1/4, as both the derivation and B's value predict.
- **Trained:** by step 20 the slopes are consistent with +1/4 and about 6 se (q) and 4 se (k) away from −1/4. The intermediate steps are noisy; k at step 5 is still in transition.
- **Loss:** it barely moved in 20 steps (about 4.3 to 4.4 throughout), so this shows the alignment switching on, not a well-trained model.
- **Source base std 0.02:** a second run with INIT_STD = 0.02 and base lr 0.005 gave −0.23 ± 0.02 at init and +2.3 to +2.6 at steps 10–20. That is strongly pre-asymptotic and matches neither claim in magnitude; it only confirms the sign flip.

### Caveat on the reading

No single exponent keeps the eps ratio fixed at both step 1 and later steps, since the quantity moves by n^(1/2) between them. If the regime were read as "size eps against the init gradient", B's −1/4 would be the answer. The text ("after any fixed number of steps", worst-case alignment, the trained-regime wd criterion) supports the trained reading, so I rule A rather than CONVENTION, at medium confidence.

```json
{"cells": [
  {"id": "blocks.*.attn.q.weight|eps|width", "verdict": "A", "correct": "1/4", "confidence": "medium",
   "measured": "init -0.231 +- 0.030; after 20 steps +0.351 +- 0.102",
   "why": "The q gradient's typical singular value is n^(1/2) x (score-gradient scale) x (k coordinate n^(-1/4)), and the score gradient goes from n^(-1/2) at init to Theta(1) once o/v training aligns o^T dL/dx with the values, giving n^(+1/4) in the trained regime the task prescribes. B's -1/4 is the init-only scale, which the measurement reproduces at step 1 but rejects by about 6 se at step 20."},
  {"id": "blocks.*.attn.k.weight|eps|width", "verdict": "A", "correct": "1/4", "confidence": "medium",
   "measured": "init -0.233 +- 0.032; after 20 steps +0.287 +- 0.140",
   "why": "By the q/k symmetry at the agreed symmetric split (both init -3/4, lr -1/4), the k gradient's singular value is n^(1/2) x Theta(1) x (q coordinate n^(-1/4)) = n^(+1/4) once the score gradient is aligned. The measured slope is -1/4 at init and consistent with +1/4 after 20 steps, about 4 se from B's value."}
]}
```

---

<!-- second (final) result event of the session, verbatim -->

The background job that just finished is the same fit I already read and reported from: it produced the identical table, so nothing changes.

The verdict stands: **A (+1/4)** for both `blocks.*.attn.q.weight|eps|width` and `blocks.*.attn.k.weight|eps|width`, at medium confidence. The measured slopes are −0.23 ± 0.03 at init and +0.35 ± 0.10 (q) and +0.29 ± 0.14 (k) after 20 steps.

The full derivation, measurement table, caveats and JSON block are in my previous message.
