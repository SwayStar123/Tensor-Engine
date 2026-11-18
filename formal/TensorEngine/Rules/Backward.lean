/- The backward rules `rules.backward` (each input's gradient scale) and `rules.member_backward`. Lean core only. -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- `rules.backward`: the gradient's scale w.r.t. each input (`none`: Python's `mono_max([])`), given the output's
    gradient scale `g`; `factor` is the op's resolved multiplier (`none` if it has no `factor` attr). -/
def backward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (List (Option Exp)) := do
  if let some rs := Gen.backwardRules op.kind then return ← rs.runBackward op xs g p factor a
  throw s!"NotImplementedError {op.kind}"

/-- `rules.member_backward`: input 0's gradient scale through one member's own rows (`none`: no gradient). -/
def memberBackward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (Option Exp) := do
  if let some rs := Gen.backwardRules op.kind then return ← rs.runMemberBackward op xs g p factor a
  throw s!"NotImplementedError {op.kind}"

end TensorEngine.Rules
