/- The forward rule `rules.primitive.forward` (`forwardPrim`): each op's output scale. Lean core only. -/
import TensorEngine.Rules.Claims.ActBoundedForward
import TensorEngine.Rules.Claims.ActHardsigmoidForward
import TensorEngine.Rules.Claims.ActReluForward
import TensorEngine.Rules.Claims.ActSigmoidForward
import TensorEngine.Rules.Claims.ActSoftplusForward
import TensorEngine.Rules.Claims.AddForward
import TensorEngine.Rules.Claims.AttendMeanPlusNoise
import TensorEngine.Rules.Claims.BoundedDecayForward
import TensorEngine.Rules.Claims.BoundedInput
import TensorEngine.Rules.Claims.ContractInitForward
import TensorEngine.Rules.Claims.ContractSelfDiagonal
import TensorEngine.Rules.Claims.ConvexMeanPlusNoise
import TensorEngine.Rules.Claims.DeltaRuleContraction
import TensorEngine.Rules.Claims.DeltaRuleUnroll
import TensorEngine.Rules.Claims.DepthmixConvexBound
import TensorEngine.Rules.Claims.DepthmixMean
import TensorEngine.Rules.Claims.DropoutForward
import TensorEngine.Rules.Claims.ExpandForward
import TensorEngine.Rules.Claims.GainForward
import TensorEngine.Rules.Claims.HyperDepthBound
import TensorEngine.Rules.Claims.HyperStreamForward
import TensorEngine.Rules.Claims.KeymaskRestriction
import TensorEngine.Rules.Claims.LerpForward
import TensorEngine.Rules.Claims.LinearInitCoherent
import TensorEngine.Rules.Claims.LinearZeroInitGrown
import TensorEngine.Rules.Claims.MulForward
import TensorEngine.Rules.Claims.NormalizedResidualForward
import TensorEngine.Rules.Claims.ReshapeForward
import TensorEngine.Rules.Claims.ResidualDepthBound
import TensorEngine.Rules.Claims.ResidualForward
import TensorEngine.Rules.Claims.RopeRotation
import TensorEngine.Rules.Claims.RouteForward
import TensorEngine.Rules.Claims.ShortconvWindow
import TensorEngine.Rules.Claims.SinkSoftmaxNormalisation
import TensorEngine.Rules.Claims.SinkhornEntries
import TensorEngine.Rules.Claims.SoftmaxUniformInit
import TensorEngine.Rules.Claims.WeightedSumCoherent
import TensorEngine.Rules.Claims.WeightedSumOrthogonal
import TensorEngine.Rules.Read

namespace TensorEngine.Rules

open Claims

/-- `primitive.forward` (the dispatch of `rules.forward` to the op's primitive): terms whose max is the output's scale
    at init, from the weight's random part (and a zero-init weight's grown part). `forward` adds the grown part of a
    pretrained weight. -/
def forwardPrim (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  let x ← nth xs 0 "xs[0]"
  let kind := op.kind
  if kind == "linear" || kind == "grouped" then
    let (fi, fo) := fans op
    let k ← ctxFactor ctx
    let p ← need p "op.param"
    match p.sigma with
    | none =>
      let gains ← updateGains fi fo (← structureOf op ctx.assumptions) (positionsOf op) (← rankOf op ctx.assumptions)
      let outs ← gains.mapM fun gain => do
        LINEAR_ZERO_INIT_GROWN.exponent [("grown", ← need p.grown "grown"), ("gain", gain), ("x", x), ("factor", k)]
      return outs.flatten
    | some sigma =>
      -- the input carries this weight's own row (weight reuse): a coherent sum (claims.LINEAR_INIT_COHERENT)
      if initCoherent op ctx.assumptions then
        return ← LINEAR_INIT_COHERENT.exponent [("sigma", sigma), ("fan_in", fi), ("x", x), ("factor", k)]
      return ← LINEAR_INIT_FORWARD.exponent [("sigma", sigma), ("fan_in", fi), ("x", x), ("factor", k)]
  if kind == "bias" then
    let p ← need p "op.param"
    let b ← match p.sigma with
      | none => need p.grown "grown"
      | some s => pure s
    return ← ADD_FORWARD.exponent [("a", x), ("b", b)]
  if kind == "act" then
    if BOUNDED_INPUT.contains op.fn then bounded x
    if op.fn == "relu" then return ← ACT_RELU_FORWARD.exponent [("x", x)]
    if ["tanh", "silu", "gelu", "relu6", "hardswish"].contains op.fn then
      return ← ACT_BOUNDED_FORWARD.exponent [("x", x)]
    if op.fn == "sigmoid" then return ← ACT_SIGMOID_FORWARD.exponent []
    if op.fn == "hardsigmoid" then return ← ACT_HARDSIGMOID_FORWARD.exponent []
    if op.fn == "bounded_decay" then return ← BOUNDED_DECAY_FORWARD.exponent []
    if ["softplus", "sqrt_softplus"].contains op.fn then return ← ACT_SOFTPLUS_FORWARD.exponent [("x", x)]
    return [x]
  if kind == "norm" then return [← normOutput op p]
  if kind == "add" then return ← ADD_FORWARD.exponent [("a", x), ("b", ← nth xs 1 "xs[1]")]
  if kind == "gain" then
    let p ← need p "op.param"
    return ← GAIN_FORWARD.exponent [("sigma", ← need p.sigma "sigma"), ("x", x)]
  if kind == "lerp" then
    let p ← need p "op.param"
    return ← LERP_FORWARD.exponent [("a", x), ("b", ← nth xs 1 "xs[1]"), ("sigma", ← need p.sigma "sigma")]
  if kind == "offset" then return ← ADD_FORWARD.exponent [("a", x), ("b", Exp.one)]
  if kind == "mul" then return ← MUL_FORWARD.exponent [("a", x), ("b", ← nth xs 1 "xs[1]")]
  if kind == "scale" then return ← GAIN_FORWARD.exponent [("sigma", ← ctxFactor ctx), ("x", x)]
  if kind == "rope" then return ← ROPE_ROTATION.exponent [("x", x)]
  if kind == "stream" then return [x]
  if kind == "reshape" then return ← RESHAPE_FORWARD.exponent [("x", x)]
  if kind == "expand" then return ← EXPAND_FORWARD.exponent [("x", x)]
  if kind == "concat" then return ← concat op (xs.map some)
  if kind == "contract" then
    let claim := if op.sameInputs || initCoherent op ctx.assumptions then CONTRACT_SELF_DIAGONAL
      else CONTRACT_INIT_FORWARD
    return ← claim.exponent [("a", x), ("b", ← nth xs 1 "xs[1]"), ("size", ← need op.over "attrs[over]"),
                              ("factor", ← ctxFactor ctx)]
  if kind == "softmax" then
    bounded x
    return ← SOFTMAX_UNIFORM_INIT.exponent [("keys", ← need op.keys "attrs[keys]")]
  if kind == "attend" then
    let keys ← need op.keys "attrs[keys]"
    let common := (← effectiveCount keys ctx.assumptions.valueIndependence).neg.smul (1 / 2)
    let v ← nth xs 1 "xs[1]"
    return prune (← ATTEND_MEAN_PLUS_NOISE.exponent [("size", keys), ("weight", x), ("mean", v.add common),
                                                     ("noise", v)])
  if kind == "residual" then
    if op.normalized then return ← NORMALIZED_RESIDUAL_FORWARD.exponent []
    let branch ← nth xs 1 "xs[1]"
    let env := [("stream", x), ("factor", ← ctxFactor ctx), ("depth", ← need op.depth "attrs[depth]"),
                ("branch", branch)]
    let kept ← match ← RESIDUAL_FORWARD.exponent env with
      | [kept, _] => pure kept
      | _ => throw "residual forward: not two terms"
    if ctx.assumptions.depthTied.contains op.outputName then
      -- the layers share their weights and read near-identical inputs: the branch outputs add coherently
      let gains ← sumGains (← need op.depth "attrs[depth]") "aligned" Exp.one
      for gain in gains do
        requireLe ((((← ctxFactor ctx).add gain).add branch).sub x) Exp.one
    else
      match ← RESIDUAL_DEPTH_BOUND.exponent env with
      | [gap] => requireLe gap Exp.one
      | _ => throw "residual depth bound: not one term"
    return [kept]
  if kind == "dropout" then    -- the mask's mean is the input (claims.DROPOUT_FORWARD), the noise ratio r the factor
    return ← DROPOUT_FORWARD.exponent [("x", x), ("ratio", ← ctxFactor ctx)]
  if kind == "depth_stack" then return [x]
  if kind == "stop_gradient" then return [x]
  if kind == "keymask" then return ← KEYMASK_RESTRICTION.exponent [("x", x)]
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
    | none => return ← DEPTHMIX_MEAN.present [("x", some x), ("sources", some n), ("p", xs[1]?)]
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
    return ← SINKHORN_ENTRIES.exponent [("size", ← need op.rows "attrs[rows].size")]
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
    let terms ← HYPER_STREAM_FORWARD.exponent [("stream", stream), ("factor", factor), ("depth", depth),
      ("write", write), ("branch", branch)]
    let kept ← nth terms 0 "kept stream"
    let gap ← nth (← HYPER_DEPTH_BOUND.exponent [("factor", factor), ("depth", depth), ("write", write),
      ("branch", branch), ("stream", stream)]) 0 "depth bound"
    requireLe gap Exp.one
    return [kept]
  throw s!"NotImplementedError {kind}"

end TensorEngine.Rules
