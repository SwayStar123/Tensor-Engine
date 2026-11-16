/- ustat_unbiased (P115 (25)-(26)): the distinct-particle U-statistic's streaming form and unbiasedness. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

theorem ustat_unbiased :
  (∀ {V D : ℕ} (x : Fin V → Fin D → ℝ) (C : Matrix (Fin D) (Fin D) ℝ),
    ∑ p, ∑ q, (if p = q then 0 else x p ⬝ᵥ Matrix.mulVec C (x q))
      = (∑ p, x p) ⬝ᵥ Matrix.mulVec C (∑ p, x p) - ∑ p, x p ⬝ᵥ Matrix.mulVec C (x p)) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {V D : ℕ} (F : Fin V → Ω → Fin D → ℝ), 2 ≤ V →
    (∀ p i, MemLp (fun ω => F p ω i) 2) → iIndepFun F → (∀ p q, IdentDistrib (F p) (F q)) → ∀ p0 : Fin V,
    ∫ ω, ((V : ℝ) * (V - 1))⁻¹ * ∑ p, ∑ q, (if p = q then 0 else F p ω ⬝ᵥ F q ω)
      = ∑ i, (∫ ω, F p0 ω i) ^ 2) := by
  sorry

end KappaEstimator
end TensorEngine
