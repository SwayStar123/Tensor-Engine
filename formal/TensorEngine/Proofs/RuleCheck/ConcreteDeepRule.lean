/- The part of `Proofs/RuleCheck/ConcreteDeep.lean` with the results about the rule model's records and helpers. -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeRule
import TensorEngine.Proofs.RuleCheck.ConcreteDeepBasic
import TensorEngine.Proofs.RuleCheck.ConcreteRule
import TensorEngine.Proofs.RuleCheck.LowerRule
import TensorEngine.Rules.Examples
import TensorEngine.Proofs.RuleCheck.ModelSpec

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 8000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-! ### node hypotheses -/

theorem lowerOK_of_kind {op : OpInfo} {p : Option ParamScales} {xs : List Exp} (h1 : (op.kind == "add") = false)
    (h2 : (op.kind == "bias") = false) (h3 : pretrainedShape p = false) : lowerOK op p xs = true := by
  simp [lowerOK, lowerOKPrim, h1, h2, h3]

/-! ### the deep transformer -/

theorem Deep.hsg13 : ∀ c, sumGains (Deep.depth 1) (chHow (Deep.ops[13]'(by decide)).op (Deep.ops[13]'(by decide)).ctx.assumptions c)
    one = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 3 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Deep.hsg18 : ∀ c, sumGains (Deep.depth 1) (chHow (Deep.ops[18]'(by decide)).op (Deep.ops[18]'(by decide)).ctx.assumptions c)
    one = pure (Deep.ods c) := by
  intro c
  match c with
  | 0 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 1 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 2 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)
  | 3 => exact eq_pure_of_run (pureLike_sumGains _ _ _) (by decide +kernel)

theorem Deep.kinds : ∀ k (hk : k < Deep.ops.length),
    ((Deep.ops[k]).op.kind == "add") = false ∧ ((Deep.ops[k]).op.kind == "bias") = false ∧
      pretrainedShape (Deep.ops[k]).p = false := by
  decide +kernel

end TensorEngine.Rules
