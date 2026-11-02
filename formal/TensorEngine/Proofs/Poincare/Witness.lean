/- Sharpness of `Var F ≤ K²`: the linear function `K x₀` is `K`-Lipschitz with variance exactly `K²`. -/
import TensorEngine.Proofs.Poincare.Lipschitz

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Poincare

/-- The linear function `K x₀` is `K`-Lipschitz. -/
theorem euclLip_linear {n : ℕ} {K : ℝ} (hK : 0 ≤ K) :
    EuclLip K fun x : Fin (n + 1) → ℝ => K * x 0 := by
  intro x y
  rw [← mul_sub, abs_mul, abs_of_nonneg hK]
  refine mul_le_mul_of_nonneg_left (Real.abs_le_sqrt ?_) hK
  exact Finset.single_le_sum (f := fun i => (x i - y i) ^ 2) (fun i _ => sq_nonneg _)
    (Finset.mem_univ 0)

private lemma integral_coord_zero {n : ℕ} {g : ℝ → ℝ} (hg : Measurable g) :
    ∫ x, g (x 0) ∂gaussPi (n + 1) = ∫ t, g t ∂gaussianReal 0 1 := by
  have hmp := measurePreserving_eval (fun _ : Fin (n + 1) => gaussianReal 0 1) 0
  rw [← hmp.map_eq, integral_map hmp.measurable.aemeasurable hg.aestronglyMeasurable]
  rfl

private lemma integral_sq_gaussianReal : ∫ t, t ^ 2 ∂gaussianReal 0 1 = 1 := by
  have h := variance_eq_sub (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp))
  rw [variance_id_gaussianReal] at h
  simpa [integral_id_gaussianReal] using h.symm

/-- The Poincare bound is attained: `Var (K x₀) = K²`. -/
theorem gvar_linear (n : ℕ) (K : ℝ) :
    gvar (gaussPi (n + 1)) (fun x => K * x 0) = K ^ 2 := by
  have hm : ∫ x, K * x 0 ∂gaussPi (n + 1) = 0 := by
    rw [integral_coord_zero (g := fun t => K * t) (by fun_prop), integral_const_mul,
      integral_id_gaussianReal]
    simp
  unfold gvar
  rw [hm]
  simp only [sub_zero, mul_pow]
  rw [integral_const_mul, integral_coord_zero (g := fun t => t ^ 2) (by fun_prop),
    integral_sq_gaussianReal, mul_one]

end TensorEngine.Poincare
