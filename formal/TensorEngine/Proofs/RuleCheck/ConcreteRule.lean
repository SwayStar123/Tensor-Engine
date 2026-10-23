/- The part of `Proofs/RuleCheck/Concrete.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.Concrete
import TensorEngine.Rules.Gains

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### deciding the evaluator's output by kernel computation -/

theorem pureLike_propagationGain (fi fo : Exp) (s : Option Exp) : PureLike (propagationGain fi fo s) := by
  unfold propagationGain maxOf Claim.exponent
  cases s <;> pl_tac

theorem pureLike_effectiveCount (size : Exp) (how : String) (d : Exp) : PureLike (effectiveCount size how d) := by
  unfold effectiveCount
  have := pureLike_value
  pl_tac
  all_goals exact this _ _

theorem pureLike_sumGains (size : Exp) (how : String) (d : Exp) : PureLike (sumGains size how d) := by
  unfold sumGains Claim.exponent
  have := pureLike_effectiveCount
  pl_tac
  all_goals exact this _ _ _

theorem pureLike_updateGains (fi fo : Exp) (how : String) (pos : Exp) (rk : Option Exp) :
    PureLike (updateGains fi fo how pos rk) := by
  unfold updateGains Claim.present Claim.exponent
  have := pureLike_sumGains
  pl_tac
  all_goals exact this _ _ _

end TensorEngine.Rules
