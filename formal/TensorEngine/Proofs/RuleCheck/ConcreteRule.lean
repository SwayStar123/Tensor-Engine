/- The part of `Proofs/RuleCheck/Concrete.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.Concrete
import TensorEngine.Proofs.RuleCheck.ModelSpec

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

theorem pureLike_acrossEffectiveCount (op : OpInfo) (a : Assumptions) (keys : Exp) :
    PureLike (acrossEffectiveCount op a keys) := by
  unfold acrossEffectiveCount
  have := pureLike_effectiveCount
  pl_tac
  all_goals exact this _ _ _

theorem pureLike_updateGains (fi fo : Exp) (how : String) (pos : Exp) (rk : Option RankSetting) :
    PureLike (updateGains fi fo how pos rk) := by
  unfold updateGains flatCapped Claim.present Claim.exponent
  have := pureLike_sumGains
  pl_tac
  all_goals exact this _ _ _

/-- An aligned gain is the single term of `sum_gains`. -/
theorem sumGains_of_alignedGain {size : Exp} {how : String} {ag : Exp} (h : alignedGain size how = pure ag) :
    sumGains size how = pure [ag] := by
  obtain ⟨e, he⟩ := pureLike_sumGains size how Exp.one
  have hrun : (alignedGain size how).run {} = .ok (ag, {}) := by rw [h]; rfl
  unfold alignedGain at hrun
  rw [he] at hrun ⊢
  cases e with
  | error x => cases hrun
  | ok ts =>
    rcases ts with _ | ⟨g, _ | ⟨g', ts⟩⟩
    · cases hrun
    · cases hrun
      rfl
    · cases hrun

end TensorEngine.Rules
