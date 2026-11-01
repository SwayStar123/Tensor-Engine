/- The backward rule `rules.backward`: each input's gradient scale. Lean core only. -/
import TensorEngine.Rules.Claims.AttendBackwardProbs
import TensorEngine.Rules.Claims.AttendBackwardValues
import TensorEngine.Rules.Claims.BlockSoftmaxDerivative
import TensorEngine.Rules.Claims.BlockSoftmaxWeights
import TensorEngine.Rules.Claims.CoefficientGradient
import TensorEngine.Rules.Claims.ContractBackwardKeys
import TensorEngine.Rules.Claims.ContractBackwardQueries
import TensorEngine.Rules.Claims.DeltaRuleBackwardBeta
import TensorEngine.Rules.Claims.DeltaRuleBackwardDecay
import TensorEngine.Rules.Claims.DeltaRuleBackwardKey
import TensorEngine.Rules.Claims.DeltaRuleBackwardQuery
import TensorEngine.Rules.Claims.DeltaRuleBackwardValue
import TensorEngine.Rules.Claims.DepthmixUniformWeights
import TensorEngine.Rules.Claims.ColumnSubstochasticTransport
import TensorEngine.Rules.Claims.DropoutForward
import TensorEngine.Rules.Claims.RouteBackwardValues
import TensorEngine.Rules.Claims.RouteWeightChange
import TensorEngine.Rules.Claims.ShortconvWindow
import TensorEngine.Rules.Claims.SinkhornStepDerivative
import TensorEngine.Rules.Claims.SparseRms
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
  let somes (ts : List Exp) : List (Option Exp) := ts.map some
  if kind == "concat" then
    let slices ← op.inputSizes.mapM fun _ => do maxOf (← RESHAPE_FORWARD.exponent [("x", g)])
    if !training then return somes slices
    let cat ← maxOf (← concat op (xs.map some))
    return somes ((slices.zip xs).map fun (s, x) => s.max ((s.add x).sub cat))
  if kind == "contract" then
    let k ← need factor "factor"
    let mut out := []
    -- da sums over the keys, db over the queries
    for (claim, other, count) in [(CONTRACT_BACKWARD_KEYS, ← nth xs 1 "xs[1]", ← need op.keys "attrs[keys]"),
        (CONTRACT_BACKWARD_QUERIES, ← nth xs 0 "xs[0]", ← need op.queries "attrs[queries]")] do
      let common := (← effectiveCount count (if training then "aligned" else a.valueIndependence)).neg.smul (1 / 2)
      out := out ++ [some (← maxOf (← claim.exponent [("grad", g), ("factor", k), ("count", count),
                                                      ("mean", other.add common), ("noise", other)]))]
    return out
  if kind == "attend" then
    let summed := (← nth op.inputSizes 1 "inputs[1]").sub (← nth op.inputSizes 0 "inputs[0]")
    let vCommon := (← effectiveCount summed (if training then "aligned" else "independent")).neg.smul (1 / 2)
    let v ← nth xs 1 "xs[1]"
    let dProbs ← ATTEND_BACKWARD_PROBS.exponent [("grad", g), ("count", summed), ("mean", v.add vCommon),
                                                  ("noise", v)]
    let queries ← need op.queries "attrs[queries]"
    let gCommon := (← effectiveCount queries (if training then "aligned" else a.valueIndependence)).neg.smul (1 / 2)
    let dValues ← ATTEND_BACKWARD_VALUES.exponent [("weight", ← nth xs 0 "xs[0]"), ("count", queries),
                                                    ("mean", g.add gCommon), ("noise", g)]
    return [some (← maxOf dProbs), some (← maxOf dValues)]
  if kind == "dropout" then    -- m g / q: the same identity as the forward
    return [some (← maxOf (← DROPOUT_FORWARD.exponent [("x", g), ("ratio", ← need factor "factor")]))]
  if kind == "depth_stack" then return [some g]
  if kind == "pool" then
    let size ← need op.block "attrs[block].size"
    let weight ← nth (← BLOCK_SOFTMAX_WEIGHTS.exponent [("size", size)]) 0 "weight"
    let dLogits ← nth (← BLOCK_SOFTMAX_DERIVATIVE.exponent
      [("v", g.add (← nth xs 0 "xs[0]")), ("size", size)]) 0 "d_logits"
    return [some (g.add weight), some dLogits]
  if kind == "depth_push" then return [some g, some g]
  if kind == "depth_read" then
    let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent
      [("sources", ← need op.depth "the depth stack's sources")]) 0 "weight"
    return xs.map fun _ => some (g.add weight)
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
  if kind == "shortconv" then
    let p ← need p "op.param"
    let taps ← need op.kernel "attrs[kernel].size"
    let mut terms := []
    if let some sigma := p.sigma then
      terms := terms ++ [← nth (← SHORTCONV_WINDOW.exponent
        [("sigma", sigma), ("taps", taps), ("x", g)]) 1 "random taps"]
    if let some grown := p.grown then
      if training || p.sigma.isNone then
        terms := terms ++ [← nth (← SHORTCONV_WINDOW.exponent
          [("sigma", grown), ("taps", taps), ("x", g)]) 0 "grown taps"]
    return [Exp.maxList terms]
  if kind == "sink_softmax" then
    return [Exp.maxList (← BLOCK_SOFTMAX_DERIVATIVE.exponent
      [("v", g), ("size", ← need op.keys "attrs[keys]")])]
  if kind == "route" then
    let top ← need op.top "attrs[top]"
    let over ← nth op.inputSizes 0 "inputs[0].size"
    let (weight, normalizer) ← routeWeights op (← nth xs 0 "xs[0]")
    let dValues ← ROUTE_BACKWARD_VALUES.exponent
      [("scale", ← need factor "factor"), ("weight", weight), ("g", g), ("top", top), ("over", over)]
    let gains ← sumGains op.outputSize (if training then "aligned" else "independent")
    let scale ← need factor "factor"
    let value ← nth xs 1 "xs[1]"
    let mut perMember := gains.map fun gain => ((scale.add g).add value).add gain
    if let some n := normalizer then
      let changed ← perMember.mapM fun m => ROUTE_WEIGHT_CHANGE.exponent [("dscore", m), ("normalizer", n)]
      perMember := changed.flatten
    let sparse ← perMember.mapM fun m => SPARSE_RMS.exponent [("x", m), ("active", top), ("total", over)]
    return [Exp.maxList sparse.flatten, Exp.maxList dValues]
  if kind == "sinkhorn" then
    return somes (← SINKHORN_STEP_DERIVATIVE.exponent
      [("v", g), ("size", ← need op.rows "attrs[rows].size")])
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
