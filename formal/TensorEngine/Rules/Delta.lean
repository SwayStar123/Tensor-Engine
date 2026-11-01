/- The change rule `rules.delta` and its per-channel use (`deltaChannels`). Lean core only. -/
import TensorEngine.Rules.Claims.BlockSoftmaxDerivative
import TensorEngine.Rules.Claims.BlockSoftmaxWeights
import TensorEngine.Rules.Claims.ColumnSubstochasticTransport
import TensorEngine.Rules.Claims.DeltaRuleStateBound
import TensorEngine.Rules.Claims.DeltaRuleUnroll
import TensorEngine.Rules.Claims.DepthmixSpreadWeights
import TensorEngine.Rules.Claims.DepthmixUniformWeights
import TensorEngine.Rules.Claims.DropoutForward
import TensorEngine.Rules.Claims.DropoutNoise
import TensorEngine.Rules.Claims.FixedSumAnnihilation
import TensorEngine.Rules.Claims.HyperStreamDeviation
import TensorEngine.Rules.Claims.RouteForward
import TensorEngine.Rules.Claims.RouteWeightChange
import TensorEngine.Rules.Claims.ShortconvWindow
import TensorEngine.Rules.Claims.SinkSoftmaxNormalisation
import TensorEngine.Rules.Claims.SinkhornStepDerivative
import TensorEngine.Rules.Gen

namespace TensorEngine.Rules

open Claims

/-- `HyperResidual._mixed`: sum_j dM_jk X_j over the deviations (FIXED_SUM_ANNIHILATION) and, for a column-sum defect,
    over the means (HYPER_STREAM_DEVIATION), each plus the sources' gain. -/
def hyperMixed (op : OpInfo) (dMixing : Option Exp) (deviations means : List Exp) (sources : Exp) :
    RuleM (List Exp) := do
  let some dm := dMixing | return []
  let mut out := []
  for dev in deviations do
    out := out ++ (← FIXED_SUM_ANNIHILATION.exponent [("change", dm), ("deviation", dev)])
  if let some e := op.defect then
    for mean in means do
      out := out ++ (← HYPER_STREAM_DEVIATION.exponent [("eps", e), ("change", dm), ("mean", mean)])
  return out.map (·.add sources)

/-- `rules._Emitted`: `m`'s terms followed by the terms it emits to other channels, which are collected, not sent. -/
def withEmits (m : RuleM (List Exp)) : RuleM (List Exp) := do
  let before := (← get).emits.length
  let ts ← m
  let s ← get
  set { s with emits := s.emits.take before }
  return ts ++ (s.emits.drop before).map (·.2)

/-- `rules.delta`: terms for the change of the output in channel `ctx.channel` (`dxs[i] = none`: input i has no
    change in this channel). -/
def delta (op : OpInfo) (xs : List Exp) (dxs : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) := do
  if let some rs := Gen.deltaRules op.kind then return ← rs.runDelta op xs dxs p ctx
  let a := ctx.assumptions
  let x ← nth xs 0 "xs[0]"
  let dx ← nth dxs 0 "dxs[0]"
  let mu := p.bind (·.mu)
  let kind := op.kind
  if kind == "concat" then return ← concat op dxs
  if kind == "contract" then
    let gain := (← alignedGain (← need op.over "attrs[over]") a.activationAlignment).add (← ctxFactor ctx)
    return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") gain
  if kind == "attend" then
    let gain ← alignedGain (← need op.keys "attrs[keys]") a.activationAlignment
    return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") gain
  if kind == "dropout" then
    let r ← ctxFactor ctx
    if noiseChannels.contains ctx.channel then
      -- input noise is masked as the input is (claims.DROPOUT_FORWARD on its change), and the op's own channel gets
      -- the fresh noise of the input at its trained scale (claims.DROPOUT_NOISE)
      let passed ← match dx with
        | none => pure []
        | some d => DROPOUT_FORWARD.exponent [("x", d), ("ratio", r)]
      let own ← if ctx.channel == dropoutNoiseChannel op then DROPOUT_NOISE.exponent [("x", x), ("ratio", r)]
        else pure []
      return passed ++ own
    -- a change: its mean passes with factor exactly 1 (a fresh mask has mean 1); the masked part is noise
    return keep [dx]
  if kind == "depth_stack" then
    let weight ← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", ← need op.depth "attrs[depth]")]
    let w ← nth weight 0 "weight"
    return keep [dx.map fun d => d.add w]
  if kind == "pool" then
    let dz ← nth dxs 1 "dxs[1]"
    let db := p.bind (·.mu)
    for change in [dz, db] do
      if let some d := change then bounded d
    let size ← need op.block "attrs[block].size"
    let weight ← nth (← BLOCK_SOFTMAX_WEIGHTS.exponent [("size", size)]) 0 "weight"
    let gain ← alignedGain size ctx.assumptions.activationAlignment
    let mut moved := []
    for change in [dz, db] do
      if let some d := change then moved := moved ++ (← BLOCK_SOFTMAX_DERIVATIVE.exponent [("v", d), ("size", size)])
    let movedOpts : List (Option Exp) := if moved.isEmpty then [none] else moved.map some
    let mut out := []
    for dw in movedOpts do out := out ++ (← productDelta (some weight) dw (some x) dx gain)
    return out
  if kind == "depth_push" then
    let depth ← need op.depth "the depth stack's sources"
    let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", depth)]) 0 "weight"
    let how := opDepthCoherencePolicy op a ctx.channel
    let gains ← sumGains depth how Exp.one
    let entry ← nth dxs 1 "dxs[1]"
    return keep ([dx] ++ gains.map fun gain => sumOpt [entry, some gain, some weight])
  if kind == "depth_read" then
    let n ← need op.depth "the depth stack's sources"
    let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", n)]) 0 "weight"
    let partialChange := (dxs[1]?).join
    let mut terms := keep [dx, partialChange.map (·.add weight)]
    for dl in ← depthReadLogitChanges op dxs p a do
      requireLe dl Exp.one
      let dw ← nth (← DEPTHMIX_SPREAD_WEIGHTS.exponent [("dl", dl), ("sources", n)]) 0 "weight"
      terms := terms ++ [((dw.add x).add (← alignedGain n a.activationAlignment))]
      if let some part := xs[1]? then terms := terms ++ [dw.add part]
    return terms
  if kind == "mix" then
    let gain := (← alignedGain (← need op.over "attrs[over]") a.activationAlignment).add (← ctxFactor ctx)
    return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") gain
  if kind == "shortconv" then
    let p ← need p "op.param"
    let taps ← need op.kernel "attrs[kernel].size"
    let aligned := if a.activationAlignment == "aligned" then 0 else 1
    let mut init := []
    if let some d := dx then
      if let some sigma := p.sigma then
        init := init ++ [← nth (← SHORTCONV_WINDOW.exponent
          [("sigma", sigma), ("taps", taps), ("x", d)]) 1 "random taps"]
        if let some share := shareOf op a then
          init := init ++ [← nth (← SHORTCONV_WINDOW.exponent
            [("sigma", sigma), ("taps", taps), ("x", d.add share)]) 0 "built change"]
    let mut update := []
    if let some m := p.mu then
      update := update ++ [← nth (← SHORTCONV_WINDOW.exponent
        [("sigma", m), ("taps", taps), ("x", x)]) aligned "tap update"]
    let mut grown := []
    if let some d := dx then
      if let some g := p.grown then
        grown := grown ++ [← nth (← SHORTCONV_WINDOW.exponent
          [("sigma", g), ("taps", taps), ("x", d)]) aligned "grown taps"]
    return update ++ init ++ grown
  if kind == "sink_softmax" then
    let keys ← need op.keys "attrs[keys]"
    let mut terms := []
    if let some d := dx then
      bounded d
      terms := terms ++ (← BLOCK_SOFTMAX_DERIVATIVE.exponent [("v", d), ("size", keys)])
    if let some db := mu then
      bounded db
      let weight ← nth (← SINK_SOFTMAX_NORMALISATION.exponent [("keys", keys)]) 0 "weight"
      terms := terms ++ [(db.add weight).add weight]
    return terms
  if kind == "route" then
    let (weight, normalizer) ← routeWeights op x
    let dscore := dx
    let dvalue ← nth dxs 1 "dxs[1]"
    let dweight ← match dscore, normalizer with
      | some d, some n => some <$> nth (← ROUTE_WEIGHT_CHANGE.exponent [("dscore", d), ("normalizer", n)]) 0 "dweight"
      | d, _ => pure d
    let top ← need op.top "attrs[top]"
    let gain ← alignedGain top a.activationAlignment
    let value ← nth xs 1 "xs[1]"
    let scale ← ctxFactor ctx
    -- MUL_DELTA's terms by index: da b, a db, da db
    let term (i : Nat) : RuleM (List Exp) :=
      ({ MUL_DELTA with terms := (MUL_DELTA.terms.drop i).take 1 } : Claim).present
        [("a", some weight), ("da", dweight), ("b", some value), ("db", dvalue)]
    let aligned (ts : List Exp) : List Exp := ts.map (·.add gain)
    -- the members' own changes (local channel of a member-private matrix use): ROUTE_FORWARD's uncorrelated sum
    let members ← match dvalue with
      | some dv =>
        if ctx.channel == "local" && op.memberValues then
          ROUTE_FORWARD.exponent [("scale", Exp.one), ("weight", weight), ("top", top), ("value", dv)]
        else aligned <$> term 1
      | none => pure []
    -- the weights' change at the init reading: its part along the output gradient is D^-1/2 of a member's term, the
    -- rest adds as an uncorrelated sum over the k members (`route.UNCORRELATED_MEMBERS`)
    let w ← term 0
    let weights ← if op.memberValues && a.gradientScale != "training" then do
        let coherent := (← alignedGain op.outputSize "independent").sub (← alignedGain op.outputSize "aligned")
        let own ← alignedGain top "independent"
        pure (w.map (fun t => (t.add gain).add coherent) ++ w.map (·.add own))
      else pure (aligned w)
    return (weights ++ members ++ aligned (← term 2)).map (·.add scale)
  if kind == "sinkhorn" then
    match dx with
    | none => return []
    | some d =>
      bounded d
      return ← SINKHORN_STEP_DERIVATIVE.exponent [("v", d), ("size", ← need op.rows "attrs[rows].size")]
  if kind == "delta_rule" then
    let q ← need (slot op xs "q") "q"
    let k ← need (slot op xs "k") "k"
    let v ← need (slot op xs "v") "v"
    let beta := (slot op xs "beta").getD Exp.one
    let keySize ← need op.keySize "attrs[key_size]"
    let memory ← need op.memory "attrs[memory]"
    let key ← alignedGain keySize a.activationAlignment
    let mem := memoryGain memory a.activationAlignment
    let env := [("beta", beta), ("q", q), ("k", k), ("v", v), ("key_sum", key), ("memory_sum", mem)]
    let mut terms := []
    for name in ["q", "k", "v", "beta"] do
      if let some change := (slot op dxs name).join then
        terms := terms ++ (← DELTA_RULE_UNROLL.exponent ((name, change) :: env.filter (·.1 != name)))
    let state ← nth (← DELTA_RULE_STATE_BOUND.exponent
      [("memory", mem), ("write", (beta.add k).add v)]) 0 "state"
    if let some change := (slot op dxs "decay").join then
      terms := terms ++ [((((q.add key).add mem).add change).add state)]
    if op.erase then
      for (name, other) in [("k", beta), ("beta", k)] do
        if let some change := (slot op dxs name).join then
          terms := terms ++ [(((((((q.add key).add mem).add change).add other).add k).add key).add state)]
    return terms
  if kind == "hyper_residual" then
    let stream ← nth xs 0 "stream"
    let write ← nth xs 2 "write"
    let branch ← nth xs 3 "branch"
    let dStream ← nth dxs 0 "d_stream"
    let dMixing ← nth dxs 1 "d_mixing"
    let dWrite ← nth dxs 2 "d_write"
    let dBranch ← nth dxs 3 "d_branch"
    let factor ← ctxFactor ctx
    let sources ← alignedGain (← need op.streamSize "attrs[stream_size]") a.activationAlignment
    if ctx.channel == "deviation" && ctx.deviationAxis == op.streamAxis then
      let terms ← match dStream with
        | some d => COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent [("x", d)]
        | none => pure []
      let writes ← productDelta (some write) dWrite (some branch) dBranch factor
      return terms ++ writes ++ (← hyperMixed op dMixing dStream.toList [stream] sources)
    let how := opDepthCoherencePolicy op a ctx.channel
    let depth ← need op.depth "attrs[depth]"
    let overDepth ← sumGains depth how Exp.one
    let through ← match dStream with
      | some d => COLUMN_SUBSTOCHASTIC_TRANSPORT.exponent [("x", d)]
      | none => pure []
    let mut writes := []
    for gain in overDepth do
      writes := writes ++ (← productDelta (some write) dWrite (some branch) dBranch (factor.add gain))
    let trained := [some stream, dStream].filterMap id
    let deviation := match (if dMixing.isSome && ctx.deviationAxis == op.streamAxis then ctx.deviation else none) with
      | some seen => seen.toList
      | none => trained
    let mixed ← hyperMixed op dMixing deviation trained sources
    let mut grown := []
    for gain in overDepth do
      grown := grown ++ mixed.map (·.add gain)
    return writes ++ through ++ grown
  throw s!"NotImplementedError {kind}"

/-- `solve._delta_terms`: the delta terms of op's output in every channel, in the order solve runs them (shared,
    local, prop); the parameter is live only in "shared" (`frozen`: no step), and each channel's own terms are
    followed by the terms the other channels' calls emitted to it (a random W rotates a shared change into a local
    one). -/
def deltaChannels (op : OpInfo) (xs : List Exp) (dS dL dP : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp × List Exp × List Exp) := do
  let before := (← get).emits.length
  let frozen := p.map fun q => ({ q with mu := none } : ParamScales)
  let tS ← delta op xs dS p { ctx with channel := "shared" }
  let tL ← delta op xs dL frozen { ctx with channel := "local" }
  let tP ← delta op xs dP frozen { ctx with channel := "prop" }
  let emitted := (← get).emits.drop before
  let into (c : String) : List Exp := (emitted.filter (·.1 == c)).map (·.2)
  return (tS ++ into "shared", tL ++ into "local", tP ++ into "prop")

end TensorEngine.Rules
