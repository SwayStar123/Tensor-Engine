/- ustat_variance (P115 (27)): the degree-2 Hoeffding variance of the distinct-particle U-statistic. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

theorem ustat_variance :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
    (∀ p i, MemLp (fun ω => F p ω i) 2) → iIndepFun F → (∀ p q, IdentDistrib (F p) (F q)) → ∀ p0 : Fin V,
    let μ : Fin D → ℝ := fun i => ∫ ω, F p0 ω i
    let S : Matrix (Fin D) (Fin D) ℝ := Matrix.of fun i j => ∫ ω, (F p0 ω i - μ i) * (F p0 ω j - μ j)
    let B : Ω → ℝ := fun ω => ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
    ∫ ω, (B ω - μ ⬝ᵥ μ) ^ 2
      = 4 / V * (μ ⬝ᵥ Matrix.mulVec S μ) + 2 / ((V : ℝ) * (V - 1)) * (S * S).trace) := by
  sorry

end KappaEstimator
end TensorEngine
