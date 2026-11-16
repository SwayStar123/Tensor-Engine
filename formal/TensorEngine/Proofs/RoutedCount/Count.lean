/- routed_count_bounds (P117 Theorem 1) and reflection_odd_cross_zero (P78 (19)). -/
import Mathlib.Probability.IdentDistrib
import Mathlib.MeasureTheory.Function.LpSeminorm.CompareExp
import Mathlib.MeasureTheory.Function.L2Space

open MeasureTheory ProbabilityTheory

namespace TensorEngine
namespace RoutedCount

theorem routed_count_bounds :
  (∀ {k D : ℕ} (a : Fin k → Fin D → ℝ),
    (k : ℝ) * ∑ e, a e ⬝ᵥ a e - (∑ e, a e) ⬝ᵥ (∑ e, a e)
      = ∑ e, ∑ f, if e < f then (a e - a f) ⬝ᵥ (a e - a f) else 0) ∧
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {k D : ℕ} (X : Fin k → Ω → Fin D → ℝ),
    (∀ e i, MemLp (fun ω => X e ω i) 2) →
    let Q : ℝ := ∫ ω, ∑ e, X e ω ⬝ᵥ X e ω
    let S : ℝ := ∫ ω, (∑ e, X e ω) ⬝ᵥ (∑ e, X e ω)
    let ρ : ℝ := (∫ ω, ∑ e, ∑ f, if e = f then 0 else X e ω ⬝ᵥ X f ω) / (((k : ℝ) - 1) * Q)
    0 < Q →
    0 ≤ S / Q ∧ S / Q ≤ k ∧ (S / Q = k ↔ ∀ e f, ∀ᵐ ω, X e ω = X f ω) ∧
      (2 ≤ k → S / Q = 1 + ((k : ℝ) - 1) * ρ ∧ -1 / ((k : ℝ) - 1) ≤ ρ ∧ ρ ≤ 1)) := by
  sorry

theorem reflection_odd_cross_zero :
  (∀ {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {E : Type*} [MeasurableSpace E] {D : ℕ} (W : Ω → E) (σ : E → E)
      (Xe Xf : E → Fin D → ℝ),
    Measurable σ → Measurable Xe → Measurable Xf → IdentDistrib (fun ω => σ (W ω)) W →
    (∀ w, Xe (σ w) = -Xe w) → (∀ w, Xf (σ w) = Xf w) →
    ∫ ω, Xe (W ω) ⬝ᵥ Xf (W ω) = 0) := by
  sorry

end RoutedCount
end TensorEngine
