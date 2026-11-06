import TensorEngine.Proofs.SinkhornSensitivity.Iterates
import TensorEngine.Proofs.SinkhornSensitivity.SweepHessian
import TensorEngine.Proofs.SinkhornSensitivity.Uniform

/-! Constants for uniform second derivatives of executed Sinkhorn potentials. -/

namespace TensorEngine.SinkhornSensitivity

/-- Pairwise span used in the variance estimates for a differentiated sweep. -/
noncomputable def sinkSecondSpan (ε H : ℝ) : ℝ := 4 + 8 / sinkGap ε H

/-- Radius of either direct Hessian forcing block in a differentiated sweep. -/
noncomputable def sinkSecondForce (ε H : ℝ) : ℝ :=
  2 + sinkSecondSpan ε H ^ 2 / 4

/-- A uniform candidate radius for the oscillation of second potential derivatives. -/
noncomputable def sinkV (ε H : ℝ) : ℝ :=
  4 * sinkSecondForce ε H / sinkGap ε H

/-- The second-derivative constants are nonnegative whenever the contraction gap is positive. -/
theorem sinkV_nonneg (ε H : ℝ) (hgap : 0 < sinkGap ε H) :
    0 ≤ sinkSecondForce ε H ∧ 0 ≤ sinkV ε H := by
  have hspan : 0 ≤ sinkSecondSpan ε H := by
    rw [sinkSecondSpan]
    positivity
  have hforce : 0 ≤ sinkSecondForce ε H := by
    rw [sinkSecondForce]
    positivity
  exact ⟨hforce, div_nonneg (mul_nonneg (by norm_num) hforce) hgap.le⟩

#print axioms sinkV_nonneg

end TensorEngine.SinkhornSensitivity
