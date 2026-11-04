/- The standard Gaussian vector law `N(0, I_k)`. -/
import Mathlib.Probability.Distributions.Gaussian.Real

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs

/-- The standard Gaussian vector N(0, I_k). -/
def stdPi (k : ℕ) : Measure (Fin k → ℝ) := Measure.pi fun _ => gaussianReal 0 1

instance (k : ℕ) : IsProbabilityMeasure (stdPi k) := by
  unfold stdPi
  infer_instance

end TensorEngine.Programs
