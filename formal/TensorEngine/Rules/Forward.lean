/- The forward rule `rules.primitive.forward` (`forwardPrim`): each op's output scale. Lean core only. -/
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

/-- `primitive.forward` (the dispatch of `rules.forward` to the op's primitive): terms whose max is the output's scale
    at init, from the weight's random part (and a zero-init weight's grown part). `forward` adds the grown part of a
    pretrained weight. -/
def forwardPrim (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  if let some rs := Gen.forwardRules op.kind then return ← rs.runForward op xs p ctx
  throw s!"NotImplementedError {op.kind}"

end TensorEngine.Rules
