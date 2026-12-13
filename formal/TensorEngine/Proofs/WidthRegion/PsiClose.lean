import TensorEngine.Proofs.WidthRegion.Growth

open MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.WidthRegion

section
variable {v : ℝ → ℝ} {C : ℝ} {p : ℕ}

lemma memLp_two_poly (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (m : ℝ) (σ2 : ℝ≥0) : MemLp v 2 (gaussianReal m σ2) := by
  rw [gaussianReal_eq_map_affine m σ2]
  have hf : Measurable fun t : ℝ => m + (NNReal.sqrt σ2 : ℝ) * t := by fun_prop
  rw [memLp_map_measure_iff hvm.aestronglyMeasurable hf.aemeasurable]
  have hmeas : Measurable (v ∘ fun t : ℝ => m + (NNReal.sqrt σ2 : ℝ) * t) := hvm.comp hf
  refine (memLp_two_iff_integrable_sq hmeas.aestronglyMeasurable).2 ?_
  have := (poly_moment_bound hvm hv hC 2 m (NNReal.sqrt σ2) (NNReal.coe_nonneg _)).1
  simpa [Function.comp_def, sq_abs] using this

lemma integral_sq_le (hvm : Measurable v) (hv : ∀ t, |v t| ≤ C * (1 + |t| ^ p)) (hC : 0 ≤ C)
    (m : ℝ) (σ2 : ℝ≥0) :
    ∫ x, v x ^ 2 ∂gaussianReal m σ2 ≤
      (2 * C) ^ 2 * (1 + |m| + (NNReal.sqrt σ2 : ℝ)) ^ (p * 2) * kap (p * 2) := by
  rw [gaussianReal_eq_map_affine m σ2, integral_map (by fun_prop) (hvm.pow_const 2).aestronglyMeasurable]
  have := (poly_moment_bound hvm hv hC 2 m (NNReal.sqrt σ2) (NNReal.coe_nonneg _)).2
  simpa [sq_abs] using this

end

end TensorEngine.WidthRegion
