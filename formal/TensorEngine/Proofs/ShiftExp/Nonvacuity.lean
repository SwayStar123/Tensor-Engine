/- Concrete positive witnesses for all three shift-expectation bounds. -/
import TensorEngine.Proofs.ShiftExp.MonotoneExpectation

open MeasureTheory ProbabilityTheory

namespace TensorEngine.ShiftExp

/-- **E5.** The identity activation and unit Gaussians make every E2--E4 left side positive. -/
theorem shift_expectation_nonvacuity :
    ∃ (F F' : ℝ → ℝ) (v τ : NNReal) (S2 B c k η ε L : ℝ),
      (∀ x, HasDerivAt F (F' x) x) ∧
      (∀ x y, |F' x - F' y| ≤ S2 * |x - y|) ∧ Measurable F' ∧
      (∀ x, 0 ≤ F' x) ∧ (∀ x, |F' x| ≤ B) ∧ 0 < B ∧
      τ ≠ 0 ∧ 0 ≤ c ∧ 0 < k ∧ 0 ≤ η ∧ 0 ≤ ε ∧ 0 < L ∧ L ≤ k * η / 2 ∧
      0 < c * (τ : ℝ) ^ 2 * (∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) *
        (1 - S2 * Real.sqrt (2 / Real.pi) * c * τ) ∧
      0 < η * (k * (Real.sqrt (2 / Real.pi) * τ) *
        ((∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) / B - S2 * k * η / 2) - ε) ∧
      0 < L * (k * (Real.sqrt (2 / Real.pi) * τ) *
        ((∫ s, F' s ^ 2 ∂(gaussianReal 0 v)) / B - L * S2 / 2) - ε) / k := by
  refine ⟨id, fun _ => 1, 1, 1, 0, 1, 1 / 4, 1, 1, 0, 1 / 2, ?_⟩
  simp [integral_const]
  constructor
  · intro x
    simpa using hasDerivAt_id x
  · positivity


end TensorEngine.ShiftExp
