/- The backward rule `rules.backward`: each input's gradient scale. Lean core only. -/
import TensorEngine.Rules.Claims.ActBackward
import TensorEngine.Rules.Claims.ActSoftplusBackward
import TensorEngine.Rules.Claims.AddBackward
import TensorEngine.Rules.Claims.AttendBackwardProbs
import TensorEngine.Rules.Claims.AttendBackwardValues
import TensorEngine.Rules.Claims.BlockSoftmaxDerivative
import TensorEngine.Rules.Claims.BlockSoftmaxWeights
import TensorEngine.Rules.Claims.BroadcastBackwardSum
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
import TensorEngine.Rules.Claims.GainBackward
import TensorEngine.Rules.Claims.KeymaskRestriction
import TensorEngine.Rules.Claims.L2NormBackward
import TensorEngine.Rules.Claims.LerpBackward
import TensorEngine.Rules.Claims.LinearBackwardAligned
import TensorEngine.Rules.Claims.LinearBackwardRandom
import TensorEngine.Rules.Claims.MulBackward
import TensorEngine.Rules.Claims.NormalizedResidualBackward
import TensorEngine.Rules.Claims.ReshapeBackwardScatter
import TensorEngine.Rules.Claims.ReshapeForward
import TensorEngine.Rules.Claims.ResidualBackward
import TensorEngine.Rules.Claims.RmsNormBackward
import TensorEngine.Rules.Claims.RouteBackwardValues
import TensorEngine.Rules.Claims.RouteWeightChange
import TensorEngine.Rules.Claims.ShortconvWindow
import TensorEngine.Rules.Claims.SinkhornStepDerivative
import TensorEngine.Rules.Claims.SoftmaxDerivative
import TensorEngine.Rules.Claims.SparseAlignedSum
import TensorEngine.Rules.Claims.SparseRms
import TensorEngine.Rules.Claims.WeightedSumCoherent
import TensorEngine.Rules.Claims.WeightedSumOrthogonal
import TensorEngine.Rules.Claims.WeightedSumVjp
import TensorEngine.Rules.Read

namespace TensorEngine.Rules

open Claims

/-- `rules.backward`: the gradient's scale w.r.t. each input (`none`: Python's `mono_max([])`), given the output's
    gradient scale `g`; `factor` is the op's resolved multiplier (`none` if it has no `factor` attr). -/
def backward (op : OpInfo) (xs : List Exp) (g : Exp) (p : Option ParamScales) (factor : Option Exp)
    (a : Assumptions) : RuleM (List (Option Exp)) := do
  let kind := op.kind
  let training := a.gradientScale == "training"
  if kind == "linear" || (kind == "grouped" && op.batched) then
    let (fi, fo) := fans op
    let structure_ ← structureOf op a
    let p ← need p "op.param"
    let mut terms := []
    if let some sigma := p.sigma then
      terms := terms ++ (← LINEAR_BACKWARD_RANDOM.exponent
        [("sigma", sigma), ("fan_out", fo), ("g", g), ("factor", ← need factor "factor")])
    if let some grown := p.grown then
      if training || p.sigma.isNone then
        if let some over := op.routedOutput then
          let active ← need op.support "attrs[support]"
          let summed ← SPARSE_ALIGNED_SUM.exponent [
            ("active", active), ("total", over), ("x", g)]
          let gains ← updateGains (fo.sub over) fi structure_ (backwardPositionsOf op) (← rankOf op a)
          for s in summed do
            for gain in gains do
              terms := terms ++ [((s.add grown).add (← need factor "factor")).add gain]
        else if structure_ == "aligned" then
          terms := terms ++ (← LINEAR_BACKWARD_ALIGNED.exponent
            [("grown", grown), ("fan_out", fo), ("g", g), ("factor", ← need factor "factor")])
        else
          let k ← need factor "factor"
          terms := terms ++ (← updateGains fo fi structure_ (backwardPositionsOf op) (← rankOf op a)).map fun gain =>
            ((g.add k).add grown).add gain
    return [Exp.maxList terms]
  if kind == "grouped" then
    if op.routedGroup != 0 && op.routedGroup != 1 then throw "invalid grouped routing"
    let p ← need p "op.param"
    let members ← need op.group "the parameter's group"
    let mut terms := []
    if let some sigma := p.sigma then
      terms := terms ++ (← LINEAR_BACKWARD_RANDOM.exponent
        [("sigma", sigma), ("fan_out", members.add op.paramFanOut), ("g", g),
         ("factor", ← need factor "factor")])
    if let some grown := p.grown then
      if training || p.sigma.isNone then
        let active ← if op.routedGroup == 1 then need op.support "attrs[support]" else pure members
        let summed ← SPARSE_ALIGNED_SUM.exponent [("active", active), ("total", members), ("x", g)]
        let gains ← updateGains op.paramFanOut op.paramFanIn (← structureOf op a)
          (backwardPositionsOf op) (← rankOf op a)
        for s in summed do
          for gain in gains do
            terms := terms ++ [((s.add grown).add (← need factor "factor")).add gain]
    return [Exp.maxList terms]
  let somes (ts : List Exp) : List (Option Exp) := ts.map some
  if kind == "bias" then return somes (← ADD_BACKWARD.exponent [("g", g)])
  if kind == "act" then
    let claim := if ["softplus", "sqrt_softplus"].contains op.fn then ACT_SOFTPLUS_BACKWARD else ACT_BACKWARD
    return somes (← claim.exponent [("g", g)])
  if kind == "reshape" then
    let inputSize ← nth op.inputSizes 0 "inputs[0]"
    if !op.outputSize.le inputSize then throw "the scatter backward needs an injective selection"
    return somes (← RESHAPE_BACKWARD_SCATTER.exponent
      [("g", g), ("output_size", op.outputSize), ("input_size", inputSize)])
  if kind == "stream" || kind == "rope" then return [some g]
  if kind == "concat" then
    let slices ← op.inputSizes.mapM fun _ => do maxOf (← RESHAPE_FORWARD.exponent [("x", g)])
    if !training then return somes slices
    let cat ← maxOf (← concat op (xs.map some))
    return somes ((slices.zip xs).map fun (s, x) => s.max ((s.add x).sub cat))
  if kind == "expand" then
    let copies := op.outputSize.sub (← nth op.inputSizes 0 "inputs[0]")
    return [some (← pickCopySum (← BROADCAST_BACKWARD_SUM.exponent [("copies", copies), ("mean", g), ("noise", g)]) a
      op.outputName)]
  if kind == "softmax" then
    return somes (← SOFTMAX_DERIVATIVE.exponent [("v", g), ("keys", ← need op.keys "attrs[keys]")])
  if kind == "residual" then
    let claim := if op.normalized then NORMALIZED_RESIDUAL_BACKWARD else RESIDUAL_BACKWARD
    let k ← residualFactor op p (← need factor "factor")
    return somes ((← ADD_BACKWARD.exponent [("g", g)]) ++ (← claim.exponent [("g", g), ("factor", k)]))
  if kind == "norm" then
    let gain ← match p with
      | some p => need p.sigma "the gain's sigma"
      | none => pure Exp.one
    let x ← nth xs 0 "xs[0]"
    if op.normKind == "l2" then
      return somes (← L2_NORM_BACKWARD.exponent [("g", g), ("gain", gain), ("size", ← need op.over "attrs[over]"),
                                                 ("x", x)])
    return somes (← RMS_NORM_BACKWARD.exponent [("g", g), ("gain", gain), ("x", x)])
  if kind == "gain" then
    let p ← need p "op.param"
    return somes (← GAIN_BACKWARD.exponent [("g", g), ("sigma", ← need p.sigma "sigma")])
  if kind == "lerp" then
    let p ← need p "op.param"
    match ← LERP_BACKWARD.exponent [("g", g), ("sigma", ← need p.sigma "sigma")] with
    | [toEnd] => return [some (g.max toEnd), some toEnd]
    | _ => throw "lerp backward: not one term"
  if kind == "offset" then return somes (← ADD_BACKWARD.exponent [("g", g)])
  if kind == "add" then return somes ((← ADD_BACKWARD.exponent [("g", g)]) ++ (← ADD_BACKWARD.exponent [("g", g)]))
  if kind == "mul" then
    return somes ((← MUL_BACKWARD.exponent [("g", g), ("other", ← nth xs 1 "xs[1]")])
                  ++ (← MUL_BACKWARD.exponent [("g", g), ("other", ← nth xs 0 "xs[0]")]))
  if kind == "scale" then return somes (← GAIN_BACKWARD.exponent [("g", g), ("sigma", ← need factor "factor")])
  if kind == "contract" then
    let keys := op.keys.getD Exp.one
    let common := (← effectiveCount keys (if training then "aligned" else a.valueIndependence)).neg.smul (1 / 2)
    let k ← need factor "factor"
    let mut out := []
    for (claim, other) in [(CONTRACT_BACKWARD_KEYS, ← nth xs 1 "xs[1]"), (CONTRACT_BACKWARD_QUERIES, ← nth xs 0 "xs[0]")] do
      out := out ++ [some (← maxOf (← claim.exponent [("grad", g), ("factor", k), ("count", keys),
                                                      ("mean", other.add common), ("noise", other)]))]
    return out
  if kind == "attend" then
    let summed := (← nth op.inputSizes 1 "inputs[1]").sub (← nth op.inputSizes 0 "inputs[0]")
    let vCommon := (← effectiveCount summed (if training then "aligned" else "independent")).neg.smul (1 / 2)
    let v ← nth xs 1 "xs[1]"
    let dProbs ← ATTEND_BACKWARD_PROBS.exponent [("grad", g), ("count", summed), ("mean", v.add vCommon),
                                                  ("noise", v)]
    let keys ← need op.keys "attrs[keys]"
    let gCommon := (← effectiveCount keys (if training then "aligned" else a.valueIndependence)).neg.smul (1 / 2)
    let dValues ← ATTEND_BACKWARD_VALUES.exponent [("weight", ← nth xs 0 "xs[0]"), ("count", keys),
                                                    ("mean", g.add gCommon), ("noise", g)]
    return [some (← maxOf dProbs), some (← maxOf dValues)]
  if kind == "dropout" then    -- m g / q: the same identity as the forward
    return [some (← maxOf (← DROPOUT_FORWARD.exponent [("x", g), ("ratio", ← need factor "factor")]))]
  if kind == "depth_stack" then return [some g]
  if kind == "stop_gradient" then return []
  if kind == "keymask" then return somes (← KEYMASK_RESTRICTION.exponent [("x", g)])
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
    let gradients := [Exp.maxList sparse.flatten, Exp.maxList dValues]
    return if op.inputSizes.length == 3 then gradients ++ [none] else gradients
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
