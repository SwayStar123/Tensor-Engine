/- The forward rule `rules.primitive.forward` (`forwardPrim`): each op's output scale. Lean core only. -/
import TensorEngine.Rules.Claims.WeightedSumCoherent
import TensorEngine.Rules.Claims.WeightedSumOrthogonal
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

open Claims

/-- `primitive.forward` (the dispatch of `rules.forward` to the op's primitive): terms whose max is the output's scale
    at init, from the weight's random part (and a zero-init weight's grown part). `forward` adds the grown part of a
    pretrained weight. -/
def forwardPrim (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  if let some rs := Gen.forwardRules op.kind then return ← rs.runForward op xs p ctx
  let x ← nth xs 0 "xs[0]"
  let kind := op.kind
  if kind == "mix" then
    let claim := if initCoherent op ctx.assumptions then WEIGHTED_SUM_COHERENT else WEIGHTED_SUM_ORTHOGONAL
    return ← claim.exponent [("size", ← need op.over "attrs[over]"), ("weight", x),
      ("x", ← nth xs 1 "xs[1]"), ("factor", ← ctxFactor ctx)]
  throw s!"NotImplementedError {kind}"

end TensorEngine.Rules
