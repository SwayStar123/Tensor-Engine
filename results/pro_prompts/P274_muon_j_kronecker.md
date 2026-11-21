# P274 — Muon weak-force susceptibility J under declared two-sided Kronecker noise: the positivity region and its engine check

You are a research mathematician with read access to the Tensor Engine repository (current directory, master at 9ca8e43e5). Read CLAUDE.md first; it is binding (theory-only engine: no fitted constants; constants come from closed forms or quadrature over the declared input law).

- Do not run tests, builds, Lean, lake, derivations or training. Tiny numpy/sympy checks of a formula are fine. Edit no file; never check out a branch (read branches with `git show <rev>:<path>`).
- Write the complete answer in your reply. Put your exact model name and id on its first line. Never kill or stop a process you did not start.
- Label every claim **proved**, **heuristic** or **numerical**, with explicit hypotheses. For any false target give the counterexample and the strongest true replacement.
- Aim for the complete end-goal theorem and rule, not the next increment, and go beyond the targets where the mathematics leads.
- Say which engine computation, stated assumption or Lean hypothesis the result verifies or replaces, at file:line, and what the engine would compute (inputs it reads, output it reports, refusal conditions).
- The givens are refereed; take them as given. Answers are under `results/pro_answers/`, referee reports under `results/pro_answers/verify/`, blind cross-checks under `results/blind/`.
- Proofs should be detailed enough to formalise in Lean 4 + Mathlib: name the lemmas needed and the existing `formal/TensorEngine/` declarations each step reuses.

## Why this matters
Fixed-memory Muon's batch/duration rule is refused in every golden Muon section. The quintic is not monotone (`tensor_engine/newton_schulz.py:140-145`), so `schedule` skips the monotone-readout certificate (`sde.py:1166-1175`) and reports "... fixed-beta stationary response and integrated covariance are underived" (`sde.py:1176-1184`). This blocks 4 664 golden cells (1 548 plain + 784 sphere Muon + 2 332 strong) and 232 HyperP sphere-Adam cells (`verify/P210.md` row 14).

P210 showed that only the drift's sign is missing. [m] = [A] − [s] and [Γ] = 0 hold once the Stein susceptibility J = E[Q_e(Z)⟨Σ⁻¹Z, ·⟩] of the executed damped NS5 map gives ⟨F, JF⟩ ≥ c‖F‖². J = jI is proved for iid entries only. Under a general Gaussian Σ the refusal is FORCED (2×2: −0.103). Gradient noise is usually modelled as Kronecker (K-FAC Σ = A ⊗ C), and a two-sided separable law with side condition number 37.6 at 1001² already fails. So a threshold lies between isotropy and that law. The V4.1/Moonlight member shapes (32×64, 64×32, 16×32, 4×64) pass the isotropic certificate, but realistic Kronecker noise is not isotropic, so they stay refused. Target: **a closed-form region in (κ_A, κ_C, m, n, e) that is sufficient, and if possible necessary, for ⟨F, JF⟩ ≥ c‖F‖² with explicit c, for every F, under declared two-sided Kronecker Gaussian innovations Σ = A ⊗ C. Give the engine check on the user's declared law, its negative control, and the golden cells it unlocks.**

Out of scope:
- #249 / P210 item 1 (Adam fixed mean-dominated response, 1 272 cells, train T-B).
- P210 item 2 (the Mehler claim: Γ(0) ≻ 0 is given).
- P264/P265, P272.
- P210 item 3's iid law is the base case to generalise, not redo.

## Givens (refereed; take as given, do not re-derive)
- `results/pro_answers/verify/P210.md` (whole), `P210-astra.txt` §2, `P210-sol.txt` :65, :91:
  - row 1: the reduction to Q_e(Z_t + uF), with u = CA/(s√V) and e = ε/(s√V); at Nesterov 0.95, C = 20, V = 12.1564, C/√V = 5.7362;
  - row 2: drift uJF + O(u³);
  - rows 3-4: Γ(0) ≻ 0 and Γ(0) ⪰ (C²/V)JΣJᵀ;
  - row 5: iid N(0, λ) gives J = jI with j ≥ (17/25)/(√((d+2)λ) + e). Acceptance: λ_min(sym J) at 3×4 is 0.395 (bound 0.182); at e = 0.5 it is 0.429 (bound 0.160); at 5×2 it is 0.360 (bound 0.196). min q(t)/t = 0.69644;
  - row 6: the band test is refuted;
  - row 7: G = XH₁ + YH₂ + √1e-3 (ZH₀ + WH₃), F = H₃ gives −0.1029 ± 0.0010 at e = 0 and −0.0701 at e = 1e-3; isotropic 2×2 gives +0.455;
  - astra's tilting proof of the finite-force sign (isotropic case).
- `verify/p91_p93.md` (whole). Scripts: `git show origin/cl-referee-p91-p93:referee/p91_p93/check_p91_separable.py`.
  - Derivable already: one-sided Kronecker (A₀ ⊗ I, I ⊗ C₀), vectors, iid entries, and ε₀ ≥ 301 for any law. Diagonal A, C are WLOG (bi-orthogonal equivariance).
  - The spike family a = (κ, 1/d·1_d), c = (1, 1/(κd)·1_d) has side condition number κd, so it grows with d. At d = 1000, κ = 0.0376: j₀₀ = −0.112 ± 0.019.
  - Its d → ∞ limit at fixed κ, j_∞ = E[XΨ(X)]/κ, is negative for 1/κ ∈ [22.4, 28.2], [119, 179] and [500, 714].
  - The mechanism: h(u) = √u·q(√u) decreases on 11 intervals; two-arm limit (h(u) − h(v))/(u − v). The 513² independent-entry array gives j₁₁ = −0.00231 ± 0.00012.
  - Damping: the rank-2 limit is negative for ε₀ ∈ (0, 0.011), (0.21, 0.71), (2.36, 10.7) and (48.3, 66.7).
- Probes: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/P210/{checks,count}.{py,out}`.

## Code
- `sde.py`:
  - `FIXED_MEMORY_RESPONSE` (137-144), `CENTRED_RESPONSE_SUSCEPTIBILITY` (164-171), `NONDEGENERATE_INNOVATIONS` (225-232), `NORM_GRADIENT_SUSCEPTIBILITY` (241-247);
  - `Innovations` (260-264), `TrainingScale` (290-308);
  - `_readout_certificate` (806-835), `_mehler_covariance` (838-844), the fixed-memory branch (1135-1184).
- `calculus.py`: `Orthogonal` (2078; `monotonicity` / `unit_ball` 2245-2251; `filtered` 2261-2262), `Momentum` (2031-2057).
- `newton_schulz.py:75-87` (the executed `orthogonalise`).
- #249: `git show origin/claude/muon-hyperp-batch-duration-1fr6ym:` with `tensor_engine/sde.py`, `tensor_engine/validate.py` (`mean_susceptibility` :2671: a validation, never a coefficient input) and `tests/test_muon_batch_duration.py`.
- Golden: `tests/golden/derivation/mlp2_relu.txt:301-315`, the refused weak-force Muon rows and then the `stationary_response='centred'` rows.

## Targets
1. **Kronecker region.** Take Z = A^{1/2}NC^{1/2}, N iid N(0, 1) of size m × n, diagonal A and C with condition numbers κ_A and κ_C, and damping e ≥ 0.
   - Prove a closed-form R(κ_A, κ_C, m, n, e) on which λ_min(sym J) ≥ c > 0, c explicit and uniform over the spectra. Add a sharper spectrum-dependent form (trace moments of A, C) if the uniform one is small.
   - The necessary side: the smallest condition number with ⟨F, JF⟩ < 0 for some Kronecker law, at finite (m, n) and as m, n → ∞ at fixed aspect.
   - Is the large-size limit at fixed (κ_A, κ_C) positive, given that the spike's condition number grows with d? Is the sign monotone in κ?
   - Where R is sharp; a boundary counterexample family is welcome.
2. **Damping and filter.** R's dependence on e, including the windows above and the ε₀ ≥ 301 edge, read after the Nesterov filter. Does the filtered stationary noise stay A ⊗ C (scaled)?
3. **Engine check.**
   - The minimal declaration of a per-member Kronecker law ((κ_A, κ_C) or spectra) as a `TrainingScale` / `Innovations` extension.
   - What `_readout_certificate`, or a branch beside `sde.py:1176`, reads: an exact-rational test of R at the member's own shape, not the stacked group.
   - The new `Stated`, the claims it rests on, and the refusal text.
   - Negative controls that must refuse: the 1001² separable law, and P210's 2×2 law (outside the class).
   - An executed `EngineOptimizer` test with injected Kronecker noise on #249's harness, slopes ±1/2 read from the derived rule.
4. **Reach.** Which of the 4 664 + 232 cells the region unlocks, by section and column. Which need more: strong (signal-dominated) cells, the sphere's tangent projection, sphere-normalised Adam?
   - The grid's ratio 0.5 is filtered-mean-dominant (0.5 × 5.74 = 2.87, P210 row 15), so a TrainingScale with filtered A/σ < 1 (base ratio ≤ 0.17) and a Kronecker law may be needed. Predict its rows from the derivation; on mlp2_relu they should equal :307-315.
   - Do the V4.1/Moonlight member shapes fall inside R for declared (κ_A, κ_C)? State the values; fit nothing.
5. **Lean.**
   - The Kronecker statement, generalising P210's L1 by signed-permutation equivariance of `Ops.orthogonalise` and the change of variables N ↦ A^{1/2}NC^{1/2}.
   - Reuse `post_filter_muon_susceptibility_trace_identity_holds`, `post_filter_muon_odd_identity_holds` (`formal/TensorEngine/Proofs/PostFilter.lean:304,121`), `hasDerivAt_entry` (`Proofs/PostFilter/CoordShift.lean:94`) and `theta_iff` (`Proofs/AdamSdeLimit/Rates.lean:22`).
   - It replaces the note at `Generated/PostFilter.lean:93-95`.

If the mathematics leads beyond these targets (a more general theorem, a sharper constant, a different engine reading), go there and say what it changes.
