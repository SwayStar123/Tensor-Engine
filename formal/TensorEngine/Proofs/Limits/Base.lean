/- Gaussian definitions shared by finite-depth limits. -/
import Mathlib
import TensorEngine.OpsReal

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Limits

/-- E ψ(Z) for Z ~ N(0, v) (v the variance). -/
def gaussAvg (ψ : ℝ → ℝ) (v : NNReal) : ℝ := ∫ z, ψ z ∂(gaussianReal 0 v)

/-- Law of an m × d weight matrix with iid standard Gaussian entries (the factor σ/√fan_in is applied by
    `Ops.linear`, as the engine fuses init std and multiplier). -/
def weightLaw (m d : ℕ) : Measure (Fin m → Fin d → ℝ) :=
  Measure.pi fun _ => Measure.pi fun _ => gaussianReal 0 1


end TensorEngine.Limits
