/- class_perm_cancellation (P87 Theorem 2): permutation-fixed vectors are class-constant and orthogonal to every residual. -/
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Matrix.MeasurableSpace
import Mathlib.Probability.IdentDistrib

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace KappaEstimator

theorem class_perm_cancellation :
  (∀ {K : ℕ} (v : Fin K → ℝ), (∀ σ : Equiv.Perm (Fin K), v ∘ σ = v) → ∀ i j, v i = v j) ∧
  (∀ {K : ℕ} (v r : Fin K → ℝ), (∀ i j, v i = v j) → ∑ i, r i = 0 → r ⬝ᵥ v = 0) ∧
  (∀ {K : ℕ} (f : Fin K → ℝ), (∀ i j, f i = f j) →
    (fun i => Real.exp (f i) / ∑ j, Real.exp (f j)) = fun _ => (K : ℝ)⁻¹) ∧
  (∀ {K : ℕ}, 0 < K → ∑ y : Fin K, (K : ℝ)⁻¹ • ((fun _ => (K : ℝ)⁻¹) - Pi.single y (1 : ℝ)) = 0) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {K : ℕ} (T : Ω → Fin K → ℝ), (∀ i, Integrable fun ω => T ω i) →
    (∀ σ : Equiv.Perm (Fin K), IdentDistrib (fun ω => T ω ∘ σ) T) →
    ∀ r : Fin K → ℝ, ∑ i, r i = 0 → r ⬝ᵥ (fun i => ∫ ω, T ω i) = 0) := by
  sorry

end KappaEstimator
end TensorEngine
