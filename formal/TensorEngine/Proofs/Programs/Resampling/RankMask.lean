/- The resampled rank mask. -/
import TensorEngine.Proofs.Programs.Resampling.ExtSpec

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate

variable {M l : ℕ} (e : ExtSpec M l)

/-- Rank failure up to k on the resampled Gaussian space. -/
def resampledRank (θ : Fin l → ℝ) (k n : ℕ) : Set (Fin n → Fin k → ℝ) :=
  {E | ∃ a : Fin k, usedLater e.mat e.K a ∧ e.limit.pivotStar a = 0 ∧
    thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E a a 0 ≠ 0}

end TensorEngine.Programs.GenX.ParamControlled
