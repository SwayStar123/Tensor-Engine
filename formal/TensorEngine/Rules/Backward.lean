/- The backward rule `rules.backward`: each input's gradient scale. Lean core only. -/
import TensorEngine.Rules.Claims.CoefficientGradient
import TensorEngine.Rules.Claims.ColumnSubstochasticTransport
import TensorEngine.Rules.Claims.DeltaRuleBackwardBeta
import TensorEngine.Rules.Claims.DeltaRuleBackwardDecay
import TensorEngine.Rules.Claims.DeltaRuleBackwardKey
import TensorEngine.Rules.Claims.DeltaRuleBackwardQuery
import TensorEngine.Rules.Claims.DeltaRuleBackwardValue
import TensorEngine.Rules.Claims.ColumnSubstochasticTransport
import TensorEngine.Rules.Claims.WeightedSumCoherent
import TensorEngine.Rules.Claims.WeightedSumOrthogonal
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
  if kind == "delta_rule" then
    let q ← need (slot op xs "q") "q"
    let k ← need (slot op xs "k") "k"
    let v ← need (slot op xs "v") "v"
    let beta := (slot op xs "beta").getD Exp.one
    let how := if training then "aligned" else "independent"
    let key ← alignedGain (← need op.keySize "attrs[key_size]") how
    let value ← alignedGain (← need op.valueSize "attrs[value_size]") how
    let memory := memoryGain (← need op.memory "attrs[memory]") how
    let channel := if op.scalarDecay then key else Exp.one
    let env := [("beta", beta), ("q", q), ("k", k), ("v", v), ("g", g), ("key_sum", key),
      ("value_sum", value), ("memory_sum", memory), ("channel_sum", channel)]
    let paths := if op.erase then 2 else 1
    let claim (name : String) := if name == "q" then DELTA_RULE_BACKWARD_QUERY else if name == "k" then
      DELTA_RULE_BACKWARD_KEY else if name == "v" then DELTA_RULE_BACKWARD_VALUE else if name == "beta" then
      DELTA_RULE_BACKWARD_BETA else DELTA_RULE_BACKWARD_DECAY
    let mut out := []
    for name in op.slots do
      out := out ++ [Exp.maxList ((← (claim name).exponent env).take paths)]
    return out
  if kind == "hyper_residual" then
    let stream ← nth xs 0 "stream"
    let write ← nth xs 2 "write"
    let branch ← nth xs 3 "branch"
    let dStream ← maxOf (← COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent [("x", g)])
    let count ← need op.featureSize "attrs[feature_size]"
    let common := (← effectiveCount count (if training then "aligned" else "independent")).neg.smul (1 / 2)
    let dMixing := Exp.maxList (← COEFFICIENT_GRADIENT.exponent [("grad", g), ("count", count),
      ("mean", stream.add common), ("noise", stream), ("factor", Exp.one)])
    let k ← need factor "factor"
    let dWrite := Exp.maxList (← COEFFICIENT_GRADIENT.exponent [("grad", g), ("count", count),
      ("mean", branch.add common), ("noise", branch), ("factor", k)])
    let weighted := if training then WEIGHTED_SUM_COHERENT else WEIGHTED_SUM_ORTHOGONAL
    let dBranch := Exp.maxList (← weighted.exponent [("size", ← need op.streamSize "attrs[stream_size]"),
      ("weight", write), ("x", g), ("factor", k)])
    return [some dStream, dMixing, dWrite, dBranch]
  throw s!"NotImplementedError {kind}"

end TensorEngine.Rules
