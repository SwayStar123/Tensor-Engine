/- The two-stage covariance: an input fluctuation and the next statistic it propagates into. -/
import Mathlib.Probability.Distributions.Gaussian.Multivariate

open MeasureTheory ProbabilityTheory Matrix
open scoped Topology RealInnerProductSpace

noncomputable section

namespace TensorEngine.CLT

/-- Covariance after adding d times the first-layer fluctuation to the fresh second-layer noise. -/
def twoStageCovariance (vf vg d : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  ![![vf, d * vf], ![d * vf, vg + d ^ 2 * vf]]

end TensorEngine.CLT
