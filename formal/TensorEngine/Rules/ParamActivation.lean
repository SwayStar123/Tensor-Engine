/- The parameter rule `rules.param_activation`: the effective parameter's gradient entries. Lean core only. -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- `rules.param_activation`: gradient entries of the effective parameter are (output grad) + this. -/
def paramActivation (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp := Exp.one) : RuleM Exp := do
  if let some rs := Gen.paramActivationRules op.kind then return ← rs.runParamActivation op xs a factor
  let _ ← need op.paramName "op.param"
  throw s!"NotImplementedError {op.kind}"

end TensorEngine.Rules
