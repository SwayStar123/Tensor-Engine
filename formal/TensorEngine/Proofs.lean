/- Proofs of the generated claim statements (`TensorEngine/Generated.lean`).

   The statements are generated from `tensor_engine/claims.py`; this file only proves them. If a
   claim changes, the generated statement changes and the proof below must be re-checked by Lean. -/
import TensorEngine.Generated

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-! ### Exponent readings (real powers of a positive base) -/

private lemma rpow_sq {N : ℝ} (hN : 0 < N) (a : ℝ) : (N ^ a) ^ 2 = N ^ (2 * a) := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hN.le, mul_comm]
  norm_num

theorem sum_of_mean_plus_noise_scaling_holds : sum_of_mean_plus_noise_scaling := by
  intro N k μ σ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 2 <;> ring

theorem linear_init_forward_scaling_holds : linear_init_forward_scaling := by
  intro N f σ ξ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem aligned_update_action_scaling_holds : aligned_update_action_scaling := by
  intro N f α ξ hN
  simp only [rpow_sq hN, ← Real.rpow_add hN]
  congr 1; ring

/-! ### Exact identities -/

theorem aligned_update_action_identity_holds : aligned_update_action_identity := by
  intro n a x
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem linear_init_forward_identity_holds : linear_init_forward_identity := by
  intro Ω _ _ n s W x hL2 hind hmean hvar
  -- Second moments of the entries: E[W_i W_j] = s² if i = j, else E[W_i] E[W_j] = 0.
  have hcross : ∀ i j, ∫ ω, W i ω * W j ω = if i = j then s ^ 2 else 0 := by
    intro i j
    split_ifs with h
    · subst h
      simpa [sq] using hvar i
    · rw [(hind.indepFun h).integral_fun_mul_eq_mul_integral (hL2 i).aestronglyMeasurable
        (hL2 j).aestronglyMeasurable, hmean i, zero_mul]
  have hint : ∀ i j, Integrable (fun ω => W i ω * W j ω) := fun i j =>
    (hL2 i).integrable_mul (hL2 j)
  calc ∫ ω, (∑ j, W j ω * x j) ^ 2
      = ∫ ω, ∑ i, ∑ j, (W i ω * W j ω) * (x i * x j) := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
        ring
    _ = ∑ i, ∑ j, (∫ ω, W i ω * W j ω) * (x i * x j) := by
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (hint i j).mul_const _]
        refine Finset.sum_congr rfl fun j _ => ?_
        exact integral_mul_const _ _
    _ = s ^ 2 * ∑ j, x j ^ 2 := by
        simp only [hcross, ite_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        ring

theorem sum_of_mean_plus_noise_identity_holds : sum_of_mean_plus_noise_identity := by
  intro Ω _ _ K m s ξ hL2 hind hmean hvar
  -- The noise part is the init-forward identity with unit coefficients: E[(Σ ξ_j)²] = K s².
  have hnoise : ∫ ω, (∑ j, ξ j ω) ^ 2 = (K : ℝ) * s ^ 2 := by
    have h := linear_init_forward_identity_holds K s ξ (fun _ => 1) hL2 hind hmean hvar
    simpa [mul_comm] using h
  have hT : MemLp (fun ω => ∑ j, ξ j ω) 2 := memLp_finsetSum _ fun j _ => hL2 j
  have hTint : Integrable (fun ω => ∑ j, ξ j ω) := hT.integrable one_le_two
  have hTmean : ∫ ω, ∑ j, ξ j ω = 0 := by
    rw [integral_finsetSum _ fun j _ => (hL2 j).integrable one_le_two]
    simp [hmean]
  have hexpand : ∀ ω, (∑ j, (m + ξ j ω)) ^ 2
      = ((K : ℝ) * m) ^ 2 + (2 * (K : ℝ) * m) * (∑ j, ξ j ω) + (∑ j, ξ j ω) ^ 2 := by
    intro ω
    rw [Finset.sum_add_distrib]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  simp_rw [hexpand]
  have hlin : Integrable (fun ω => ((K : ℝ) * m) ^ 2 + (2 * (K : ℝ) * m) * ∑ j, ξ j ω) :=
    (integrable_const _).add (hTint.const_mul _)
  rw [integral_add hlin hT.integrable_sq, integral_add (integrable_const _) (hTint.const_mul _),
    integral_const, integral_const_mul, hTmean, hnoise]
  simp
  ring

end TensorEngine
