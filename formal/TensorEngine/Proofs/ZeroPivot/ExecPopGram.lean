import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.GaussMoments
import TensorEngine.Proofs.ActLower.Gaussian

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- An appended Gaussian innovation adds its variance to the second moment of any combination. -/
lemma sq_innovation_le_integral {m : ℕ} (ν : Measure (Row m)) [IsProbabilityMeasure ν] (A : Row m → ℝ)
    (c : ℝ) (hint : Integrable (fun p : Row m × ℝ => (A p.1 + c * p.2) ^ 2) (ν.prod (gaussianReal 0 1))) :
    c ^ 2 ≤ ∫ p, (A p.1 + c * p.2) ^ 2 ∂ν.prod (gaussianReal 0 1) := by
  have hz1 : Integrable (fun z : ℝ => z) (gaussianReal 0 1) := (memLp_id_gaussianReal 1).integrable le_rfl
  have hz2 : Integrable (fun z : ℝ => z ^ 2) (gaussianReal 0 1) := TensorEngine.ActLower.integrable_sq_gauss 1
  have hinner (u : Row m) : ∫ z, (A u + c * z) ^ 2 ∂gaussianReal 0 1 = A u ^ 2 + c ^ 2 := by
    have hexp : ∀ z : ℝ, (A u + c * z) ^ 2 = A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 := fun z => by ring
    simp_rw [hexp]
    have h1 : Integrable (fun z : ℝ => A u ^ 2 + (2 * A u * c) * z) (gaussianReal 0 1) :=
      (integrable_const _).add (hz1.const_mul _)
    have h2 : Integrable (fun z : ℝ => c ^ 2 * z ^ 2) (gaussianReal 0 1) := hz2.const_mul _
    calc ∫ z, A u ^ 2 + (2 * A u * c) * z + c ^ 2 * z ^ 2 ∂gaussianReal 0 1
        = (∫ z, A u ^ 2 + (2 * A u * c) * z ∂gaussianReal 0 1) + ∫ z, c ^ 2 * z ^ 2 ∂gaussianReal 0 1 :=
          integral_add h1 h2
      _ = A u ^ 2 + c ^ 2 := by
          rw [integral_add (integrable_const _) (hz1.const_mul _), integral_const, integral_const_mul,
            integral_const_mul, integral_id_gaussianReal, TensorEngine.integral_sq_std]
          simp
  rw [integral_prod _ hint]
  simp_rw [hinner]
  have hg := hint.integral_prod_left
  simp_rw [hinner] at hg
  calc c ^ 2 = ∫ _ : Row m, c ^ 2 ∂ν := by simp
    _ ≤ _ := integral_mono (integrable_const _) hg fun u => by nlinarith [sq_nonneg (A u)]

end TensorEngine.BorelFeedback
