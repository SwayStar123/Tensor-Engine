/- The forward rule `rules.primitive.forward` (`forwardPrim`): each op's output scale. Lean core only. -/
import TensorEngine.Rules.Claims.AttendMeanPlusNoise
import TensorEngine.Rules.Claims.ContractInitForward
import TensorEngine.Rules.Claims.ContractSelfDiagonal
import TensorEngine.Rules.Claims.ConvexMeanPlusNoise
import TensorEngine.Rules.Claims.DeltaRuleContraction
import TensorEngine.Rules.Claims.DeltaRuleUnroll
import TensorEngine.Rules.Claims.DepthmixConvexBound
import TensorEngine.Rules.Claims.DepthmixMean
import TensorEngine.Rules.Claims.DepthmixUniformWeights
import TensorEngine.Rules.Claims.DropoutForward
import TensorEngine.Rules.Claims.HyperDepthBound
import TensorEngine.Rules.Claims.HyperDepthSumCoherent
import TensorEngine.Rules.Claims.RouteForward
import TensorEngine.Rules.Claims.ShortconvWindow
import TensorEngine.Rules.Claims.SinkSoftmaxNormalisation
import TensorEngine.Rules.Claims.SinkhornExecuted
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
  if kind == "concat" then return ← concat op (xs.map some)
  if kind == "contract" then
    let claim := if op.sameInputs || initCoherent op ctx.assumptions then CONTRACT_SELF_DIAGONAL
      else CONTRACT_INIT_FORWARD
    return ← claim.exponent [("a", x), ("b", ← nth xs 1 "xs[1]"), ("size", ← need op.over "attrs[over]"),
                              ("factor", ← ctxFactor ctx)]
  if kind == "attend" then
    let keys ← need op.keys "attrs[keys]"
    let common := (← effectiveCount keys ctx.assumptions.valueIndependence).neg.smul (1 / 2)
    let v ← nth xs 1 "xs[1]"
    return prune (← ATTEND_MEAN_PLUS_NOISE.exponent [("size", keys), ("weight", x), ("mean", v.add common),
                                                     ("noise", v)])
  if kind == "dropout" then    -- the mask's mean is the input (claims.DROPOUT_FORWARD), the noise ratio r the factor
    return ← DROPOUT_FORWARD.exponent [("x", x), ("ratio", ← ctxFactor ctx)]
  if kind == "depth_stack" then return [x]
  if kind == "pool" then
    let z ← nth xs 1 "xs[1]"
    bounded z
    if let some p := p then
      let bias ← match p.sigma with
        | some s => pure s
        | none => need p.grown "the pool bias's grown scale"
      bounded bias
    let size ← need op.block "attrs[block].size"
    let common := (← effectiveCount size ctx.assumptions.valueIndependence).neg.smul (1 / 2)
    return prune (← CONVEX_MEAN_PLUS_NOISE.exponent [("size", size), ("mean", x.add common), ("noise", x)])
  if kind == "depth_push" then
    requireLe ((← nth xs 1 "xs[1]").sub x) Exp.one
    return [x]
  if kind == "depth_read" then
    let n ← need op.depth "the depth stack's sources"
    let p ← need p "op.param"
    match p.sigma with
    | none =>
      if ctx.assumptions.depthTied.contains op.stream then
        let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", n)]) 0 "weight"
        return (← DEPTHMIX_CONVEX_BOUND.exponent [("x", x)]) ++ (xs[1]?.map (·.add weight)).toList
      return ← DEPTHMIX_MEAN.present [("x", some x), ("sources", some n), ("p", xs[1]?)]
    | some sigma =>
      requireLe (sigma.add (initGain op.outputSize)) Exp.one
      let terms ← xs.mapM fun value => DEPTHMIX_CONVEX_BOUND.exponent [("x", value)]
      return terms.flatten
  if kind == "mix" then
    let claim := if initCoherent op ctx.assumptions then WEIGHTED_SUM_COHERENT else WEIGHTED_SUM_ORTHOGONAL
    return ← claim.exponent [("size", ← need op.over "attrs[over]"), ("weight", x),
      ("x", ← nth xs 1 "xs[1]"), ("factor", ← ctxFactor ctx)]
  if kind == "shortconv" then
    let p ← need p "op.param"
    let taps ← need op.kernel "attrs[kernel].size"
    match p.sigma with
    | none => return (← SHORTCONV_WINDOW.exponent
        [("sigma", ← need p.grown "grown"), ("taps", taps), ("x", x)]).take 1
    | some sigma => return (← SHORTCONV_WINDOW.exponent
        [("sigma", sigma), ("taps", taps), ("x", x)]).drop 1
  if kind == "sink_softmax" then
    bounded x
    let p ← need p "op.param"
    bounded (← match p.sigma with | none => need p.grown "grown" | some s => pure s)
    return ← SINK_SOFTMAX_NORMALISATION.exponent [("keys", ← need op.keys "attrs[keys]")]
  if kind == "route" then
    let (weight, _) ← routeWeights op x
    return ← ROUTE_FORWARD.exponent [("scale", ← ctxFactor ctx), ("weight", weight),
      ("top", ← need op.top "attrs[top]"), ("value", ← nth xs 1 "xs[1]")]
  if kind == "sinkhorn" then
    bounded x
    return ← SINKHORN_EXECUTED.present [("size", some (← need op.rows "attrs[rows].size"))]
  if kind == "delta_rule" then
    let q ← need (slot op xs "q") "q"
    let k ← need (slot op xs "k") "k"
    let v ← need (slot op xs "v") "v"
    let beta := (slot op xs "beta").getD Exp.one
    let keySize ← need op.keySize "attrs[key_size]"
    let memory ← need op.memory "attrs[memory]"
    if let some decay := slot op xs "decay" then bounded decay
    if op.erase then
      let stability ← nth (← DELTA_RULE_CONTRACTION.exponent
        [("beta", beta), ("k", k), ("size", keySize)]) 0 "stability"
      requireLe stability Exp.one
    let how := if op.sameInputs || initCoherent op ctx.assumptions then "aligned" else "independent"
    return ← DELTA_RULE_UNROLL.exponent [("beta", beta), ("q", q), ("k", k), ("v", v),
      ("key_sum", ← alignedGain keySize how), ("memory_sum", memoryGain memory "independent")]
  if kind == "hyper_residual" then
    let stream ← nth xs 0 "stream"
    let write ← nth xs 2 "write"
    let branch ← nth xs 3 "branch"
    let factor ← ctxFactor ctx
    let depth ← need op.depth "attrs[depth]"
    if let some defect := op.defect then
      if !(defect.add depth).le Exp.one then
        throw "ValueError column sums fall short; depth transfer is undetermined"
    let bound := if ctx.assumptions.depthTied.contains op.outputName then HYPER_DEPTH_SUM_COHERENT
      else HYPER_DEPTH_BOUND
    let gap ← nth (← bound.exponent [("factor", factor), ("depth", depth), ("write", write),
      ("branch", branch), ("stream", stream)]) 0 "depth bound"
    requireLe gap Exp.one
    return [stream]
  throw s!"NotImplementedError {kind}"

end TensorEngine.Rules
