/- The part of `Proofs/RuleCheck/Backward2.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.BackwardBasic
import TensorEngine.Proofs.RuleCheck.Present

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

theorem upper_count_half {n : ℝ → ℝ} {e : Exp} (hn : ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r e) :
    Upper A r n (e.smul (1 / 2)) :=
  ⟨1, fun N hN => by
    rw [hn N hN, val_smul, one_mul]; push_cast; rw [show 2 * (1 / 2 * val A r e) = val A r e by ring]⟩

/-- The max of two terms bounds a sum of two quantities of those scales. -/
theorem upper_max2 (hr : ∀ a, 0 ≤ r a) {q q1 q2 : ℝ → ℝ} {e1 e2 : Exp} (h1 : Upper A r q1 e1)
    (h2 : Upper A r q2 e2) (hq : ∀ N : ℝ, 1 ≤ N → q N ≤ q1 N + q2 N) : Upper A r q (e1.max e2) :=
  upper_of_upperSum hr (upperSum_append (upperSum_single h1) (upperSum_single h2) hq) rfl

end TensorEngine.Rules
