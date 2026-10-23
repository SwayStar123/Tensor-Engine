/- The part of `Proofs/RuleCheck/LinkContract.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

namespace TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

/-- (Σ_c y_c)² ≤ d Σ_c y_c² (Cauchy–Schwarz). -/
theorem sq_sum_le_card_mul (d : ℕ) (y : Fin d → ℝ) : (∑ c, y c) ^ 2 ≤ d * ∑ c, y c ^ 2 := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun _ : Fin d => (1 : ℝ)) y
  simpa using h

end TensorEngine.Rules
