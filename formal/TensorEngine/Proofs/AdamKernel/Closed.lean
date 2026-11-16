/- gaussian_psi_closed: E[X psi(Y)] = C E psi'(sqrt V Z) for jointly Gaussian X, Y (Stein's identity after the regression of X on Y). -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign
import TensorEngine.Proofs.AdamPositions.Pair
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamKernel

theorem gaussian_psi_closed :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {R : ℕ} (Z : Fin R → Ω → ℝ) (a b : Fin R → ℝ),
    iIndepFun Z → (∀ l, HasLaw (Z l) (gaussianReal 0 1)) → a ≠ 0 →
    let X : Ω → ℝ := fun ω => ∑ l, b l * Z l ω
    let Y : Ω → ℝ := fun ω => ∑ l, a l * Z l ω
    let C : ℝ := ∑ l, a l * b l
    let V : ℝ := ∑ l, a l * a l
    ∫ ω, X ω * Real.sign (Y ω) = C * (Real.sqrt (2 / Real.pi) / Real.sqrt V) ∧
      ∀ ε : ℝ, 0 < ε →
        ∫ ω, X ω * (Y ω / (|Y ω| + ε)) = C * ∫ z, ε / (Real.sqrt V * |z| + ε) ^ 2 ∂(gaussianReal 0 1)) := by
  sorry

end AdamKernel
end TensorEngine
