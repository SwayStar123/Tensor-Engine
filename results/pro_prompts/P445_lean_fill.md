You are a Lean 4 + Mathlib formalization worker in the Tensor Engine repo. Your working directory is a git worktree.

Task: replace every `sorry` in `formal/TensorEngine/Proofs/VardimRate/TransposeExponent.lean` with a complete proof.
Edit ONLY that file. Do not change any theorem statement, name, binder or hypothesis. You may add private helper
lemmas above the theorems and add Mathlib imports at the top of that file if needed.

Forbidden: `sorry`, `admit`, `axiom`, `native_decide`, `implemented_by`, `unsafe`, deriving `False` from anything,
sorry'd helper lemmas, assuming a conclusion as a hypothesis. You cannot run `lake` or `lean` (no compiler is available
to you), so write proofs that are robust without compiler feedback:
- Verify every Mathlib lemma name you use by searching the Mathlib sources at
  `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/formal/.lake/packages/mathlib/Mathlib` with read-only
  commands (`rg`, `cat`). Check the exact argument order and implicitness. Never guess a name.
- Prefer small explicit steps (`have`, `calc`, `gcongr`, `omega`, `positivity`, `simp only [...]` with named lemmas,
  `Finset.sum_*` lemmas) over fragile `simp`/`aesop` calls whose success you cannot check.
- Look at nearby files for house style, e.g. `formal/TensorEngine/Proofs/VardimRate/SharedStepWitness.lean` and
  `formal/TensorEngine/Proofs/VardimRate/BorelWitness.lean` (Gaussian lemmas such as `gaussianReal`, variance and
  `Measure.pi` usage).

Proof sketches:
1. `spikeDegree_le`: strong induction on t (`Nat.strong_induction_on`), proving the dg bound first, then dh.
   dg: for r ∈ refocus t, 1 ≤ r < t; if r = 1 then dh 0 = 0; else the induction hypothesis at r − 1 ≥ 1 gives
   dh (r−1) ≤ (p+1)^(r/2) ≤ (p+1)^((t−1)/2) (`Nat.pow_le_pow_right`, since r/2 ≤ (t−1)/2 by `omega`/`Nat.div_le_div_right`).
   Use `Finset.sup_le` and `max_le`. dh: for r ∈ reads t, r ≤ t, so dg r ≤ (p+1)^((t−1)/2) (r < t by the induction
   hypothesis, r = t by the dg bound just proved); then (p+1) * (p+1)^((t−1)/2) = (p+1)^((t+1)/2) for t ≥ 1
   (`pow_succ`, and (t−1)/2 + 1 = (t+1)/2 by `omega`).
2. `aat_row_eq`: unfold `Matrix.mulVec`, `Matrix.dotProduct` (or `dotProduct`), `Matrix.mul_apply`,
   `Matrix.transpose_apply`; swap the double sum (`Finset.sum_comm`), split off i = 0 with `Finset.add_sum_erase`
   (or `Finset.sum_erase_add`), then `ring_nf`/`Finset.mul_sum` to match.
3. `reflection_half`: the law of (v, Y) is the product of the laws (`indepFun_iff_map_prod_eq_prod_map_map` or the
   current Mathlib name), and so equals the law of (−v, Y) by `hsymm`. Hence E₊ := {Y ∈ B, ⟨v, f Y⟩ ≥ 0, ‖v‖² ≥ a} and
   E₋ := {Y ∈ B, ⟨v, f Y⟩ ≤ 0, ‖v‖² ≥ a} have equal measure (E₋ is the preimage of E₊'s defining set under
   (x, y) ↦ (−x, y), and ‖−x‖² = ‖x‖²). The event {Y ∈ B, ‖v‖² ≥ a} ⊆ E₊ ∪ E₋, so its measure is ≤ P E₊ + P E₋ = 2 P E₊
   (`measure_union_le`, `two_mul`). Express each event as the preimage under ω ↦ (v ω, Y ω) of a measurable set in
   (Fin N → ℝ) × β and use `Measure.map_apply`.
4. `gaussian_sqnorm_half`: Chebyshev. Let S x = ∑ i, x i ^ 2 under μ = Measure.pi (gaussianReal 0 (1/N)). Each x i ^ 2
   has mean 1/N and variance 2/N² (Gaussian fourth moment 3σ⁴), coordinates are independent (`iIndepFun_pi` or
   similar), so E S = 1 and Var S = 2/N. Then μ {S < 1/2} ≤ μ {|S − 1| ≥ 1/2} ≤ (2/N)/(1/4) = 8/N ≤ 1/2 for N ≥ 16
   (`meas_ge_le_variance_div_sq`). Conclude via the complement (probability measure). If the variance route is
   heavy, an alternative is Markov on (S − 1)² with E(S − 1)² = 2/N computed by expanding the square and using
   independence (`IndepFun.integral_mul`) and the Gaussian moments available in Mathlib (search `gaussianReal` and
   `variance`, `integral_id_gaussianReal`, `variance_id_gaussianReal`, `centralMoment`, fourth moment). Find what
   Mathlib actually provides before choosing.

When done, reply with: for each theorem, whether it is fully proved, the Mathlib lemmas it relies on (with the file
where you verified each name), and any step you are unsure compiles.
