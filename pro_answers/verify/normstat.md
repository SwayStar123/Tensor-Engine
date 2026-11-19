# Referee: `normstat-fable.txt`

Referee scripts (own, numpy): `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_normstat/{norm_1n.py,lnf_sim.py,lnf_fix.py}`.
Nothing was run through the engine. Shapes were read from code: `tests/test_first_step_mhc.py` BASE (vocab 64, d 32,
d_ff 64), batch × seq from the todo. The logit std is s = 1 at the base shape: the head's std is the CLT base gain
1/√32 (`linear.base_gain`, `base.base_std`), ln_f's gain starts at 1 and its ε is machine ε, so |ŷ|² = n and
s² = σ_W² n = 1 whatever is upstream. The 0.41–0.55 / 0.20 / 0.44 figures exist only in `docs/todo.md`. No test or
probe records them; the mHC tests at 2×4 record ln_f 0.88 Adam / 0.73 SGD (findings 2026-11-15).

**Already on an unmerged branch.** `cl-v41-mhc-gated` (553e8441b, findings 2026-11-19) diagnoses ln_f the same way
(norm gains had no population gradient; `gain_population`, set to 0 under a later ε-free norm) and `_gated_mix` the
same way (`Stat.shared_scale`). It also diagnoses the head's 0.85 (the two-point loss-hit law). Treat this answer as an
independent confirmation and a spec for checking that branch, not as new work.

## 1. Proved claims

| Claim | Verdict |
|---|---|
| P1: per-row backward mean square; Φ(m), Φ_c(m_c) | Correct (re-derived) |
| P2: exchangeability, E[x_i² φ(m)] = E[m φ(m)] | Correct, and trivial (average over i). It settles the stated "own-square covariance" for the mean square the engine reads. |
| P3: Laplace-transform quadrature for E Φ(m), E[x_i²(m+ε)^−k]; LayerNorm via e^{s x̄²} = E_g e^{√(2s) g x̄} | Correct (Tonelli, positive integrands). "n > 2 iff" needs f(0) > 0 for the "only if". My MC agrees with the quadrature within 1.3 SE in all 12 cells (uniform, Laplace, Gaussian; n = 8, 32; ε = 0, 0.3). |
| P4: 1/n and 1/n² expansions of E 1/(m+ε), E Φ, E t, and the covariance | Correct (re-derived; Gaussian check n/(n−2) ✓). The table's "+1/n (rule 6a)" column is the additive truncation, not 6a's multiplicative form: at n = 8, 6a gives 0.9625 / 1.422 / 1.094 (uniform / Laplace / Gaussian, ε = 0) against the table's 0.975 / 1.50 / 1.125. At n = 32 the two differ by under 0.5%. |
| P6: Euler, Σγ_i ∂L/∂γ_i = (1/K)Σ_u⟨z_u − b, e_u⟩ | Correct; exact to 1e-15 in simulation. |
| P7: Stein mean, E g_i = σ_W²(1 − E\|p\|²) = A/n | Correct (W independent of ŷ and of the targets). Simulation: n·μ = 0.958–0.970 ± 0.002–0.007 against 0.961, with or without an MLP or residual upstream. Targets drawn from p: n·μ = 0.006 ± 0.003 and −0.010 ± 0.011. |
| P5: output kurtosis | Heuristic, not checked beyond its Gaussian limit (✓) |

## 2. The ln_f claim: the cause is right; the fix is incomplete

Recomputed (d = 32, V = 64, s = 1, K = B·T = R, uniform targets). In the table, "pred" is the engine's reading: zero
mean, incoherent noise σ_W² E|e|²/K. Each cell gives SGD / Adam.

| B×T | z² | pred/meas, closed form | pred/meas, sim (plain; MLP) | + mean | + mean + mean_sd | recorded |
|---|---|---|---|---|---|---|
| 8×16 | 3.65 | 0.215 / 0.413 | 0.20 / 0.41; 0.17 / 0.41 | 0.94 / 1.00; 0.77 / 0.99 | 1.00 / 1.01; 1.00 / 1.06 | 0.20 / 0.41; plain+MLP 0.44 |
| 2×32 | 1.83 | 0.354 / 0.557 | 0.33 / 0.56; 0.29 / 0.55 | 0.94 / 1.00; 0.80 / 0.98 | 1.01 / 1.02; 1.01 / 1.07 | Adam 0.55 |
| 2×4 | 0.23 | 0.811 / 0.897 | 0.78 / 0.92; 0.74 / 0.92 | 0.95 / 1.02; 0.91 / 1.03 | 1.03 / 1.06; 1.02 / 1.09 | mHC 0.73 / 0.88 |

- **Cause: right.** The missing population mean reproduces every recorded Adam number and the 8×16 SGD number.
  Removing the per-draw target mean E_t[g | draw] leaves residual noise equal to the incoherent closed form within
  1.2% (resid/sd_c = 0.987–0.990).
- **The answer misattributes its leftover.** It assigns the leftover to correlations that `Coherence` models. It is a
  per-draw spread of the target mean (`GradientLaw.mean_sd`), coherent over the uses: the ŷ_i² spread over the drawn
  tokens and their collisions, Σ_v W_vi² (relative 2/V), and with a relu MLP the shared relu-mean direction.
  mean_sd/sd_c is 0.58 (plain, 8×16) and 1.19 (MLP, 8×16). Without it SGD stays at 0.77 after the fix.
- **SGD 0.20 vs 0.35 at 2×32.** The mean model predicts 0.29–0.35 at 2×32, so it cannot give 0.20 there together with
  Adam 0.55. Under this model SGD ≈ Adam² only at 8×16. The todo line most likely quotes the 8×16 SGD figure for both
  shapes; no raw number exists to decide. It is a falsifiable prediction: the control under (c) settles it.

## 3. Rule (c) as written breaks inner norms

- **Tower argument (exact).** Take an untied head W independent of its input x, independent targets, and an ε-free
  final norm. Then E_W[∂L/∂h_out | below] = (1/ρ)P·σ_W² E(1 − |p|²) ŷ_out = 0, because Pŷ_out = 0.
  - So every parameter below the final norm has population mean exactly 0. That includes norms inside residual
    branches, so the answer's "neither 0 nor isotropic, state it" is wrong.
  - In general the expected-loss gradient is that of (σ_W² E(1 − |p|²) / 2R) Σ_u |x_u|², with x the head's input,
    not the op's output.
- **Executed (sim).** An inner pre-norm gain in embed + MLP(norm(embed)) → ln_f → head: measured mean 8e-6 ± 1e-5
  (30k draws), entry sd 9.4e-3. Rule (c) assigns 1.06e-2 there, since `g.removed` names the stream and not the gain's
  output. That is z ≈ 1.1, about 2.3× on SGD.
  - Without the residual, rule (c) assigns 3.2e-2 against entry sd 1.6e-2, where Euler makes Σ_i g_i = 0 exactly.
  - Every pre-norm block's gain would break.
- **Other gaps:**
  - A tied head violates P7's independence (conformance test :1114 ties the head to the embedding): (c) must check
    `measurable.independent_of_weight` or refuse.
  - `population_gradient` linearises the softmax (factor 1, not 1 − E|p|²): 4% high on the mean at s = 1, V = 64,
    and 8% on SGD's mean². The engine already computes E|p|² (`p_sq`, step_constants:1454).
- **The same tower test applies to lerp / sink_softmax's means.** They are nonzero only where their output reaches the
  head input without an ε-free normalisation in between. This is unchecked here; audit both.

## 4. `_gated_mix` √(π/2): correct

From the code (test_first_step_mhc.py:229): the doubly stochastic mix of identical copies returns x, so
y_k = embed[τ] ∘ E_gate[τ] for every copy k. E_gate's gradient is embed[τ]_i · Σ_{k,u∈τ} δ_uki, a product of two
Gaussians that shares one draw over every use and copy: E|ab| = (2/π)σσ′, against the √(2/π) of a Gaussian. Predicted
/ measured is √(π/2) = 1.253 under Adam and 1 under SGD, which matches the recorded 1.22–1.23 and SGD within budget.
`xh` is off the gradient path: the Sinkhorn logits of copies get no gradient. The branch measured E|g|/rms 0.626 and
kurtosis 9.6, against 2/π = 0.637 and 9. The verdict on the head (0.85, not diagnosed) is superseded by the branch.

## 5. Verdicts

- 1/n factor: proved, for independent equal-variance entries.
- Exact quadrature: proved, for independent entries with a known L(a).
- "ln_f is not `NORM_STATISTIC_AT_MEAN`": correct.
- ln_f cause (missing population mean): correct, the dominant part. A second missing piece, mean_sd, holds SGD at
  0.77–0.94.
- Rule (c): unsafe as written (inner norms, tied heads).
- `_gated_mix`: correct (heuristic, matches the code and the branch's measurements).

## 6. Implementation spec (order a, b, c; c carries the factor 2)

**(a) Norm statistic.**
- **Rule.** Replace the at-mean line with f(r)/(ms + ε) · (1 + v r²), v = Var m/(E m)² derived from structure. Do not
  use (x.kurt − 1)/n.
  - The at-mean branch also receives `SCALED_ROWS` and `None` rows (linear maps of dense rows, stream sums). Their
    entries share a scale, so v = (1 + v_in)(1 + 2/n) − 1, not (κ_marg − 1)/n.
  - Sim (n = n_a = 32, linear of relu rows): MC 1.237; at-mean 0.969; marginal-kurtosis factor 1.044; true-v factor
    1.190. So (κ − 1)/n is right only for structurally independent entries.
  - `SCALED_ROWS`: exact by nesting `chi2_mean` inside the input row's χ² law.
  - Where v is not derived, keep the statement.
- **Controls:**
  - Executed i.i.d. uniform / Laplace rows match within 2 SE at n = 32, with the factor-off mutant failing.
  - A linear of relu rows, with the marginal-kurtosis mutant failing.
  - The statement disappears only on derived cases.

**(b) E t.**
- **Rule.** xhat.rms² = r(1 − (κ − 1)r(1 − r)/n), or v in place of (κ − 1)/n. Exact by `chi2_mean` for Gaussian rows.
- **Control.** A norm at ε = 0.3 ms: the measured gain column energy E y_i² against the rule, with the t(E m) mutant
  failing. It matters only at ε ~ ms.

**(c) Population gradient of a norm gain (or bias).**
- **Rule.** mean = σ_W² (1 − E|p|²)/R · Σ_u ⟨x_u, ∂x_u/∂θ_i⟩, with x the head's input. Equivalently, reconcile with the
  branch's `gain_population`:
  - Nonzero only where the gain's output reaches the head input without an ε-free normalisation; with ε, scale by the
    retained radial share.
  - 0 for anything below an ε-free final norm.
  - Refuse for a tied or non-independent head.
  - Use `p_sq`, not the linearisation.
- **mean_sd.** Add it from the spread of (1/K)Σ_u ŷ_ui² over entries: tokens and collisions, the input's pair
  correlation and shared mean direction. Add the W column-norm term 2/V.
- **Controls (executed, shipped path):**
  1. The measured n·mean(g_ln_f) equals s²(1 − E|p|²).
  2. Targets drawn from softmax(logits) (monkeypatch `validate._record_pass`): the mean vanishes, and the noise
     matches the engine's zero-mean reading within 1% (sim: 0.992–1.006).
  3. An inner pre-norm gain and a gain followed by a gain-free norm: predicted mean 0, with the isotropic-mean mutant
     failing.
  4. A tied head refuses.
  5. Predicted / measured at 8×16, 2×32 and 2×4 under SGD and Adam, before and after, three seeds-blocks. This
     settles the 2×32 SGD number (predicted 0.29–0.35 before, ≈ 1.0 after mean + mean_sd).
