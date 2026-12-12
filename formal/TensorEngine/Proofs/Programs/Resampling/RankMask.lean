/- The resampled rank mask and local growth conditions. -/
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

/-- Growth uniform locally in θ and polynomial in the entire (moment,row) vector. -/
def GlobalNear (δ : ℝ) : Prop :=
  (∀ a < e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.φ a (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q) ∧
  ∀ b ≤ e.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖θ - e.center‖ ≤ δ →
    |e.ψ b (m, θ) u| ≤ C * (1 + ‖(m, u)‖)^q

end TensorEngine.Programs.GenX.ParamControlled
