# Referee report: `q_proj` / `k_proj` eps along width (linked group 1)

**Verdict: B (−3/4) for both cells.** The measured gradient scale of both tensors starts at n^(−5/4) on the first backward pass and settles at about n^(−3/4) once a few steps of training have aligned things. A's −5/4 is the first-step value only.

## Derivation

Under the agreed cells, q/k init std ∝ n^(−3/4), so q and k coordinates are ~n^(−1/4) and the source's fixed scaling is `head_dim ** -0.5` ~ n^(−1/2). The input x to `q_proj` is an RMSNorm output with Θ(1) coordinates.

- **Gradient of the weight.** ∂L/∂W_q = Σ (∂L/∂q) xᵀ with ∂L/∂q = Σ_j (∂L/∂s_ij) · k_j · scaling. So the entry scale is |∂L/∂s| · n^(−1/4) · n^(−1/2) = |∂L/∂s| · n^(−3/4). The same holds for k by symmetry.
- **Scale of ∂L/∂s (score gradient).** ∂L/∂s_ij is, up to the softmax Jacobian, ⟨∂L/∂z_i, v_j⟩, a sum over ~n coordinates. Here z is the attention mix fed to `o_proj`, and ∂L/∂z = W_oᵀ g has coordinates ~1/n.
  - At init, W_o is independent of v, so the sum is a random walk: √n · n^(−1) = n^(−1/2). The weight gradient is then n^(−5/4).
  - After any step on `o_proj`, ΔW_o ∝ g zᵀ makes W_oᵀ g correlated with z, which is a mixture of the v's. The sum becomes coherent: n · n^(−1) = Θ(1). The weight gradient is then n^(−3/4).
- **Which one eps should track.** This alignment comes from `o_proj`/`v_proj` learning, not from q/k, so it appears after one step regardless of the q/k eps. Adam's √v̂ (β₂ = 0.95) is dominated by the larger trained-regime gradients from step 2 onward. Criterion 4 asks for a fixed ratio to that quantity, and the regime's "standard worst-case alignment" clause and the wd criterion both use the trained regime.
- **Cost of each choice.** With −3/4, only the first step has eps/√v̂ growing as n^(1/2), a one-step transient. With −5/4, eps/√v̂ shrinks as n^(−1/2) for all later steps, so the ratio drifts with size permanently.

B's declared family {−3/4 trained, −5/4 first step only} is exactly this. The agreed lr (−5/4), wd (5/4) and depth (−1) cells do not depend on the choice.

## Measurement

**Predictions fixed beforehand:** both claims predict a slope of −5/4 for the q/k gradient RMS at step 0. After a few steps, A predicts it stays at −5/4 and B predicts it moves to −3/4, with the score-gradient slope going from −1/2 to 0.

**Setup:** given source (plus a `retain_grad` on the scores), depth 1, widths 32–1024 (6 sizes), 4 seeds, a fresh (4, 8) batch per step with next-token targets, AdamW with betas (0.9, 0.95). Slopes are log-log fits ± standard error.

Base lr 2e-2:

| step | q grad RMS slope | k grad RMS slope | ∂L/∂score RMS slope |
|---|---|---|---|
| 0 | −1.279 ± 0.010 | −1.271 ± 0.011 | −0.506 ± 0.008 |
| 4 | −0.74 ± 0.11 | −0.85 ± 0.11 | −0.05 ± 0.08 |
| 7 | −0.82 ± 0.06 | −0.88 ± 0.07 | −0.04 ± 0.04 |
| 10 | −0.78 ± 0.04 | −0.78 ± 0.07 | −0.02 ± 0.04 |

Base lr 3e-3 (slower alignment):

| step | q grad RMS slope | k grad RMS slope | ∂L/∂score RMS slope |
|---|---|---|---|
| 0 | −1.279 ± 0.010 | −1.271 ± 0.011 | −0.506 ± 0.008 |
| 4 | −0.97 ± 0.03 | −0.98 ± 0.02 | −0.21 ± 0.02 |
| 12 | −0.95 ± 0.04 | −0.97 ± 0.03 | −0.17 ± 0.03 |

- **Step 0** matches the shared −5/4 prediction.
- **At lr 2e-2**, steps 4–10 sit between −0.71 and −0.91, with −0.78 ± 0.04 (q) and −0.78 ± 0.07 (k) at step 10 (tabulated rows; steps 1–3 were not printed for this run). This is consistent with −3/4 and many standard errors from −5/4. The score-gradient slope goes from −0.51 to about 0, as the derivation says.
- **At lr 3e-3** the slopes are pre-asymptotic: −0.95 overall and about −0.87 on the three largest widths at step 12. They match neither claim exactly but have clearly left −5/4 and are drifting toward −3/4.

**Caveats:**
- The exponents for the non-disputed parameters were not given, so I assumed standard ones: embed init/lr −1/2, `head_multiplier` −1/2, other matrices init −1/2 and lr −1, gains lr 0.
- The loss barely moved in these few steps, so this tests gradient scale under early alignment, not a converged model.
- The runs used B's eps exponent; I did not rerun with A's. Base eps was 1e-8, far below the gradients, so this should not affect the slopes.

```json
{"cells": [
  {"id": "blocks.*.attn.q_proj.weight|eps|width", "verdict": "B", "correct": "-3/4", "confidence": "medium",
   "measured": "q grad RMS slope -1.279 +- 0.010 at step 0; -0.78 +- 0.04 at step 10 (lr 2e-2); -0.95 +- 0.04 at step 12 (lr 3e-3, pre-asymptotic)",
   "why": "The weight gradient is |dL/dscore| * n^(-3/4), and dL/dscore goes from n^(-1/2) at init to Theta(1) once o_proj/v alignment appears after one step, so the quantity eps is added to scales as n^(-3/4) in the trained regime. A's -5/4 holds only for the first step and would let eps/sqrt(v) shrink as n^(-1/2) for all later steps."},
  {"id": "blocks.*.attn.k_proj.weight|eps|width", "verdict": "B", "correct": "-3/4", "confidence": "medium",
   "measured": "k grad RMS slope -1.271 +- 0.011 at step 0; -0.78 +- 0.07 at step 10 (lr 2e-2); -0.97 +- 0.03 at step 12 (lr 3e-3, pre-asymptotic)",
   "why": "Symmetric to q_proj: the key gradient is |dL/dscore| * q * scaling, which is n^(-3/4) once the score gradient is Theta(1) after alignment. The measured slope moves from -5/4 at init to about -3/4 within a few steps, matching B's declared family and choice."}
]}
```