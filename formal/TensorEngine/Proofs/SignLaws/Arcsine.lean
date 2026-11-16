/- sign_product_arcsine: E[sign Z1 sign Y] = (2/pi) arcsin rho and the orthant probability, by polar coordinates. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.MeasureTheory.Integral.Prod
import Mathlib.Analysis.SpecialFunctions.PolarCoord

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace SignLaws

theorem sign_product_arcsine :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] (Z1 Z2 : Ω → ℝ) (ρ : ℝ),
    IndepFun Z1 Z2 → HasLaw Z1 (gaussianReal 0 1) → HasLaw Z2 (gaussianReal 0 1) → |ρ| ≤ 1 →
    let Y : Ω → ℝ := fun ω => ρ * Z1 ω + Real.sqrt (1 - ρ ^ 2) * Z2 ω
    ∫ ω, Real.sign (Z1 ω) * Real.sign (Y ω) = 2 / Real.pi * Real.arcsin ρ ∧
      (volume {ω | 0 < Z1 ω ∧ 0 < Y ω}).toReal = 1 / 4 + Real.arcsin ρ / (2 * Real.pi)) := by
  sorry

end SignLaws
end TensorEngine
