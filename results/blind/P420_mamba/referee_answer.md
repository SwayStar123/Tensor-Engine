**Verdict for linked group 1: CONVENTION.** A's exponents are the gradient scale at initialisation, B's are the gradient scale after training, and both lie in the family B declared (c = 1 and c = 0). If one member has to be chosen, I would pick A's.

## Derivation

Eps is added to sqrt(v_hat), so its exponent is the width exponent of the per-entry gradient. I took the agreed cells as given: B_proj and C_proj init n^-1, hidden matrices init fan_in^-1/2 with lr n^-1, and a mu-P head (std n^-1), which makes dL/d(stream coordinate) ~ n^-1 and therefore dL/dy_c ~ n^-1.

- **B_proj / C_proj.** The gradient of a C_proj entry is x_c' · Σ_c (dL/dy_c) h_{c,k}, with h_{c,k} ∝ B_k.
  - At init, B_k ~ n^-1/2 (2n random terms of size n^-1) and the sum over c is unaligned: √n · n^-1 · n^-1/2 = **n^-1**.
  - After one Adam step, B_k and C_k move by n · lr = Θ(1), and out_proj's update aligns dL/dy_c with y_c: n · n^-1 · 1 = **n^0**.
  - B_proj is symmetric, with the roles of B and C swapped.
- **dt path.** dL/ds_c ∝ Σ_k C_k B_k x_c · dL/dy_c ~ C·B / n.
  - At init this is n^-1/2 · n^-1/2 · n^-1 = **n^-2**; after training it is **n^-1**.
  - dt_proj.bias has gradient dL/ds_c, and dt_proj.weight has dL/ds_c · r_j with r_j = Θ(1), so both inherit it.
  - dt_in has gradient x_c' · Σ_c W_dt_proj[c,j] dL/ds_c, which is √n · n^-1/2 times the above: the same exponent.

The quantity eps is added to therefore moves by exactly one power of n between step 0 and the trained regime, because the scan path sits at a B·C saddle at init. No static eps keeps a fixed ratio at both times, so rule 4 is genuinely ambiguous for these five tensors.

## Measurement

Setup: depth 1, widths 64 to 2048 (six sizes), 5 seeds, AdamW with eps ≈ 0, the agreed init and lr exponents, and a fixed batch of 2×6. The quantity is the per-entry gradient RMS, fitted as a log-log slope against n.

Predictions made before looking: A predicts −2 / −1 (dt / B,C); B predicts −1 / 0.

| parameter | step 0 | step 1 | step 2 | step 5 | step 10 |
|---|---|---|---|---|---|
| `dt_in.weight` | −1.95 ± 0.08 | −1.61 ± 0.11 | −1.08 ± 0.20 | −1.33 ± 0.11 | −1.13 ± 0.11 |
| `dt_proj.weight` | −1.94 ± 0.08 | −1.66 ± 0.11 | −1.13 ± 0.22 | −1.39 ± 0.11 | −1.13 ± 0.11 |
| `dt_proj.bias` | −2.00 ± 0.08 | −1.64 ± 0.10 | −1.11 ± 0.19 | −1.33 ± 0.10 | −1.22 ± 0.10 |
| `B_proj.weight` | −0.99 ± 0.07 | −0.29 ± 0.06 | −0.14 ± 0.11 | −0.32 ± 0.11 | −0.00 ± 0.14 |
| `C_proj.weight` | −0.97 ± 0.06 | −0.33 ± 0.06 | −0.18 ± 0.10 | −0.37 ± 0.12 | −0.03 ± 0.14 |
| RMS of B_t (for reference) | −0.51 ± 0.02 | −0.27 ± 0.02 | −0.22 ± 0.03 | −0.10 ± 0.02 | −0.11 ± 0.02 |

- **Step 0 matches A** on all five cells.
- **Step 10 matches B** on B_proj and C_proj. The dt cells are at −1.1 to −1.2, which is 1 to 2 standard errors from B's −1 and far from A's −2; I read that as slightly pre-asymptotic, since the B_t values are still at slope −0.1.

A second run made eps deliberately large (base eps equal to the init gradient RMS at n = 32) and applied each side's exponents:

| scheme | eps / grad slope, step 0 | eps / grad slope, step 10 | RMS of B_t slope, step 10 |
|---|---|---|---|
| A | 0.0 ± 0.08 | −0.72 to −0.79 (± 0.11–0.15) | −0.11 ± 0.02 |
| B | +0.94 to +1.00 (± 0.06–0.08) | +0.58 to +0.65 (± 0.09–0.11) | −0.38 ± 0.02 |

- **Under A**, the ratio is fixed at init, B and C reach Θ(1) on schedule, and eps then becomes negligible, so Adam tends to its eps-free limit.
- **Under B**, eps swamps the first-step gradient as n grows. With eps this large, B_t and C_t still shrink with width at step 10 (slope −0.38, where Θ(1) would give 0), and the ratio had not settled to a fixed value by step 10.

Two caveats on the measurement:

- **Head init.** The init-time exponents depend on the head init, which is not among the cells I was shown. With head std n^-1/2 instead, step-0 slopes were −1.45 to −1.50 (dt) and −0.46 to −0.50 (B, C), matching neither claim. The step-10 slopes in that run were −2.1 to −2.7, which I could not interpret and did not use.
- **Large-eps test.** B's stall only matters when eps is comparable to the init gradient; with a typical tiny base eps it is invisible at these widths.

## Verdict

- **Two readings.** A reads "the quantity eps is added to" as the gradient at initialisation; B reads it as the gradient in the trained, aligned regime. Each is correct under its reading, and the measurements confirm both.
- **Which the text supports.** Rule 4 names no time. The regime's emphasis on trained alignment (rules 2 and 5) leans towards B's reading, and B's declaration of the family is the more complete answer. But the regime also demands maximal update "at initialisation and after any fixed number of steps", and only A's member guarantees that in the strict limit.
- **Why I would pick A's member.** An eps that is too small is harmless, while one that is too large delays the escape from the B·C saddle by a number of steps that grows with n.
- **Internal consistency.** Each side is consistent across the group: both shift all five cells by the same amount, and the dt cells sit exactly one power below B and C. B's other declared freedoms (B/C init ≤ −1, the dt_in ↔ dt_proj trade) are on agreed cells and do not affect this.

```json
{"cells": [
 {"id": "blocks.*.mixer.dt_in.weight|eps|width", "verdict": "CONVENTION", "correct": "family -1-c, c in [0,1]: -2 at init (A), -1 trained (B); pick -2", "confidence": "medium", "measured": "step 0: -1.95 +- 0.08; step 10: -1.13 +- 0.11", "why": "The gradient scale is n^-2 at init because B_t and C_t are both n^-1/2 there, and n^-1 once one Adam step makes them Theta(1); A matches the first, B the second. No static eps keeps a fixed ratio at both times; A's member is the one that cannot stall the first steps."},
 {"id": "blocks.*.mixer.dt_proj.weight|eps|width", "verdict": "CONVENTION", "correct": "family -1-c, c in [0,1]: -2 at init (A), -1 trained (B); pick -2", "confidence": "medium", "measured": "step 0: -1.94 +- 0.08; step 10: -1.13 +- 0.11", "why": "Its gradient is dL/ds_c times a Theta(1) feature, so it scales as C*B/n: n^-2 at init and n^-1 trained. A is the init reading and B the trained reading of rule 4, both inside B's declared family."},
 {"id": "blocks.*.mixer.dt_proj.bias|eps|width", "verdict": "CONVENTION", "correct": "family -1-c, c in [0,1]: -2 at init (A), -1 trained (B); pick -2", "confidence": "medium", "measured": "step 0: -2.00 +- 0.08; step 10: -1.22 +- 0.10", "why": "The bias gradient is dL/ds_c itself, n^-2 at init and n^-1 after B_t and C_t train to Theta(1). The step-10 slope is closer to B's value but slightly pre-asymptotic; the two claims differ only in which time they match."},
 {"id": "blocks.*.mixer.B_proj.weight|eps|width", "verdict": "CONVENTION", "correct": "family -c, c in [0,1]: -1 at init (A), 0 trained (B); pick -1", "confidence": "medium", "measured": "step 0: -0.99 +- 0.07; step 10: -0.00 +- 0.14", "why": "The gradient is proportional to C_t times an alignment factor: n^-1 at the init saddle and n^0 after training. With a deliberately large eps, B's exponent left B_t shrinking with width at step 10 (slope -0.38) while A's did not (-0.11), so A's member is safer although B's matches the steady state."},
 {"id": "blocks.*.mixer.C_proj.weight|eps|width", "verdict": "CONVENTION", "correct": "family -c, c in [0,1]: -1 at init (A), 0 trained (B); pick -1", "confidence": "medium", "measured": "step 0: -0.97 +- 0.06; step 10: -0.03 +- 0.14", "why": "This mirrors B_proj: the gradient is proportional to B_t, giving n^-1 at init and n^0 trained. A fixes the eps/gradient ratio at init and B fixes it in the trained regime, and rule 4 does not say which time counts."}
]}
```
