/- damped_sign_gap: the damped step's pointwise and Gaussian mean-square gap from sign, and the Cauchy-Schwarz step. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Probability.Independence.Basic
import Mathlib.Basic.Real.Sign

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace AdamKernel

theorem damped_sign_gap :
  (∀ ε y : ℝ, 0 < ε → |y / (|y| + ε) - Real.sign y| ≤ min 1 (ε / |y|)) ∧
  (∀ ε : ℝ, 0 < ε → ∀ v : NNReal, v ≠ 0 →
    ∫ y, (y / (|y| + ε) - Real.sign y) ^ 2 ∂(gaussianReal 0 v)
      ≤ 4 * ε / (Real.sqrt (2 * Real.pi) * Real.sqrt v)) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (X Y : Ω → ℝ) (ε : ℝ), 0 < ε → MemLp X 2 → Measurable Y →
    |(∫ ω, X ω * (Y ω / (|Y ω| + ε))) - ∫ ω, X ω * Real.sign (Y ω)|
      ≤ Real.sqrt (∫ ω, X ω ^ 2) * Real.sqrt (∫ ω, (Y ω / (|Y ω| + ε) - Real.sign (Y ω)) ^ 2)) := by
  sorry

end AdamKernel
end TensorEngine
