import TensorEngine.Proofs.CLT.IidVector
import TensorEngine.Proofs.CLT.ScaledGaussianDerivative

open MeasureTheory ProbabilityTheory Matrix

noncomputable section

namespace TensorEngine.CLT

/-- Fresh row covariance plus the shared fluctuation of the preceding feature energy. -/
def layerTestCovariance {ι : Type*} (ν : Measure ℝ) (g : ι → ℝ → ℝ)
    (κ : ℝ) (d : ι → ℝ) : Matrix ι ι ℝ :=
  fun i j => testCov ν g i j + κ * d i * d j

end TensorEngine.CLT
