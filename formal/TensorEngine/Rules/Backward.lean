/- The backward rule `rules.backward`: each input's gradient scale. Lean core only. -/
import TensorEngine.Rules.Claims.CoefficientGradient
import TensorEngine.Rules.Claims.WeightedSumVjp
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

open Claims

/-- `rules.backward`: the gradient's scale w.r.t. each input (`none`: Python's `mono_max([])`), given the output's
    gradient scale `g`; `factor` is the op's resolved multiplier (`none` if it has no `factor` attr). -/
def backward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (List (Option Exp)) := do
  let kind := op.kind
  let training := a.gradientScale == "training"
  if let some rs := Gen.backwardRules kind then return ← rs.runBackward op xs g p factor a
  if kind == "mix" then
    let count ← need op.summed "the mix gradient's summed coordinates"
    let common := (← effectiveCount count (if training then "aligned" else "independent")).neg.smul (1 / 2)
    let dWeights ← COEFFICIENT_GRADIENT.exponent [("grad", g), ("count", count),
      ("mean", (← nth xs 1 "xs[1]").add common), ("noise", ← nth xs 1 "xs[1]"),
      ("factor", ← need factor "factor")]
    -- summed over the target dims: aligned in training, independent terms at init
    let targets ← alignedGain (op.targets.getD Exp.one) (if training then "aligned" else "independent")
    let dValues ← WEIGHTED_SUM_VJP.exponent [("grad", g), ("weight", ← nth xs 0 "xs[0]"),
      ("factor", ← need factor "factor")]
    return [Exp.maxList dWeights, Exp.maxList (dValues.map (·.add targets))]
  throw s!"NotImplementedError {kind}"

end TensorEngine.Rules
