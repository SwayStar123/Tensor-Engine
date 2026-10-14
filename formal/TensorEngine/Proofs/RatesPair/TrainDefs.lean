/- The explicit constants of the one-step training rate (`Train.lean`): the linear growth constant of the four row
   functions of the μP step, the Gaussian moment E (1 + ‖r‖)⁴ of one row, and the constant of
   `RatesPair.outAfter_rate`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Training.Limit

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.RatesPair

open TensorEngine.Programs TensorEngine.Programs.Training

variable {d : ℕ}

/-- The common linear growth constant D of a, b, e, g (as in `Training.outAfter_limit`). -/
def growD (φ : ℝ → ℝ) (Lφ M η : ℝ) (ξ ξ' : Fin d → ℝ) : ℝ :=
  1 + inA ξ + inA ξ' + |η| * (|φ 0| + Lφ * inA ξ) + |η| * |gram ξ ξ'| * M

/-- The Gaussian moment E (1 + ‖r‖)⁴ over one row r ~ N(0, I_(d+1)). -/
def mom4 (d : ℕ) : ℝ := ∫ r, ((1 + ‖r‖) ^ 2) ^ 2 ∂(stdPi (d + 1))

/-- The explicit constant of the rate. -/
def trainConst (φ : ℝ → ℝ) (Lφ M Lℓ Bℓ η : ℝ) (ξ ξ' : Fin d → ℝ) : ℝ :=
  ((1 + Bℓ) * growD φ Lφ M η ξ ξ' * |φ 0| + (1 + Bℓ) ^ 2 * growD φ Lφ M η ξ ξ' ^ 2 * Lφ) * Real.sqrt (mom4 d)
    + Lℓ * ((|φ 0| + Lφ * inA ξ) ^ 2 * mom4 d
        + 2 * (2 * (1 + Bℓ) * growD φ Lφ M η ξ ξ' ^ 2 * Lφ + growD φ Lφ M η ξ ξ' * |φ 0|) ^ 2 * mom4 d) / 2


end TensorEngine.RatesPair
