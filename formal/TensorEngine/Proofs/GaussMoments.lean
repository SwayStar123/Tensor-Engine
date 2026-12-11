/- The second moment of a centred Gaussian, proved once: `Var = E z²` read off Mathlib's variance. -/
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory

namespace TensorEngine

/-- E z² = v for z ~ N(0, v). -/
theorem integral_sq_gaussianReal_zero (v : NNReal) : ∫ z, z ^ 2 ∂(gaussianReal 0 v) = v := by
  have h := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at h
  simpa using h.symm

/-- E z² = 1 for z ~ N(0, 1). -/
theorem integral_sq_std : ∫ z, z ^ 2 ∂(gaussianReal 0 1) = 1 := by
  simpa using integral_sq_gaussianReal_zero 1

end TensorEngine
