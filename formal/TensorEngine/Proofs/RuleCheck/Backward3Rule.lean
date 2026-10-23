/- The part of `Proofs/RuleCheck/Backward3.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.ConcatBasic
import TensorEngine.Rules.Claims.ReshapeForward
import TensorEngine.Rules.Gains
import TensorEngine.Rules.Op

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

theorem concat_slices (op : OpInfo) (g : Exp) :
    (op.inputSizes.mapM fun _ => do maxOf (← RESHAPE_FORWARD.exponent [("x", g)]))
      = (pure (op.inputSizes.map fun _ => one.add g) : RuleM (List Exp)) := by
  have hone : ∀ s, (do maxOf (← RESHAPE_FORWARD.exponent [("x", g)]) : RuleM Exp).run s = .ok (one.add g, s) := by
    intro s
    simp [maxOf, need, maxList, Claim.exponent, Claim.termValue, RESHAPE_FORWARD]
    rfl
  have hf : (fun _ : Exp => (do maxOf (← RESHAPE_FORWARD.exponent [("x", g)]) : RuleM Exp))
      = fun _ => pure (one.add g) := by
    funext _; funext s
    exact hone s
  rw [hf]
  funext s
  exact mapM_pure_run (fun _ => one.add g) s op.inputSizes

theorem maxOf_of_some {ts : List Exp} {m : Exp} (h : maxList ts = some m) : maxOf ts = pure m := by
  unfold maxOf need; rw [h]

end TensorEngine.Rules
