/- The Lean model of the engine's per-op exponent rules (`tensor_engine/rules.py`), on exponent vectors (`Exp`).

   One function per rule, mirroring the Python case by case (same op kinds, same branches, same claims read
   with the same input names), so that a wiring bug in either shows up as a disagreement in
   `tests/test_rulecheck_differential.py`, which compares this model with `rules.py` on every op of real
   derivations. The claims' coefficients are not restated here: they are read from `Rules/Claims.lean`,
   generated from `tensor_engine/claims`. Only `Mono` evaluation is modelled (not the `Affine` linear-program
   pass, which runs the same Python code on symbolic exponents).

   Python name ↦ Lean name: `sum_gains` ↦ `sumGains`, `_effective_count` ↦ `effectiveCount`, `_prune` ↦ `prune`,
   `aligned_gain` ↦ `alignedGain`, `update_gains` ↦ `updateGains`, `propagation_gain` ↦ `propagationGain`,
   `_l2_shift` ↦ `l2Shift`, `_norm_output` ↦ `normOutput`, `_concat` / `concat_total` ↦ `concat` / `concatTotal`,
   `_product_delta` ↦ `productDelta`, `_residual_factor` ↦ `residualFactor`, `forward`, `delta`, `backward`,
   `param_activation` ↦ `paramActivation`; `primitive.forward` ↦ `forwardPrim`. Lean core only (linked into the `rulecheck` executable). -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Rules.Claims

namespace TensorEngine.Rules

open Claims

/-- `assumptions.Propagation`: the exponent of the part of each linear use's input change that was built through the
    weight's transpose, relative to the change (`none`: no part is built; `Exp.one` is the exponent 0, the whole change
    built), per use (its output tensor's name), and the value of the uses not listed. -/
structure Propagation where
  shares : List (String × Option Exp) := []
  default : Option Exp := some Exp.one

/-- `rules.Assumptions` (the same fields and defaults). -/
structure Assumptions where
  updateAlignment : String := "aligned"
  structures : List (String × String) := []
  propagation : Propagation := {}   -- Python: None (not derived) reads as `Propagation()`
  activationAlignment : String := "aligned"
  gradientScale : String := "training"
  valueIndependence : String := "1"
  updateRanks : List (String × Exp) := []   -- per-parameter cap R on a "flat" update's rank
  usesRank : List String := []              -- parameters whose cap is `USES_RANK` (this use's hard count); disjoint from `updateRanks`
  initCoherent : Option (List String) := none   -- output names of the ops coherent at init (weight reuse)
  depthTied : List String := []   -- output names of the residual ops whose block shares every weight across depth
  copyCommon : Option (List String) := none   -- sums over copies (expand) whose gradients have a common part (none: all)

/-- `rules.ParamScales`: `none` for an absent part (zero init, frozen parameters). -/
structure ParamScales where
  sigma : Option Exp
  mu : Option Exp
  grown : Option Exp := none

/-- What the rules read from an `Op`: its kind, attrs, the sizes of its tensors and its parameter's shape.
    `none` for an attribute the op does not have (Python: `op.attrs[key]` raises, `op.attrs.get(key, ONE)`
    defaults). -/
structure OpInfo where
  kind : String
  fn : String := ""                  -- attrs["fn"] (act)
  paramName : Option String := none  -- op.param.name
  paramFanIn : Exp := Exp.one        -- op.param.fan_in  (size of its in_dims)
  paramFanOut : Exp := Exp.one       -- op.param.fan_out (size of its out_dims)
  transpose : Bool := false          -- attrs.get("transpose")
  positions : Option Exp := none     -- attrs.get("positions", ONE)
  uses : Option Exp := none          -- attrs.get("uses", ONE)
  actionPositions : Option Exp := none -- attrs.get("action_positions", positions)
  backwardActionPositions : Option Exp := none -- attrs.get("backward_action_positions", action positions)
  normKind : String := ""            -- attrs.get("norm_kind")
  over : Option Exp := none          -- total_size(attrs["over"])
  keys : Option Exp := none          -- attrs["keys"]
  top : Option Exp := none           -- route: selected members
  rows : Option Exp := none          -- sinkhorn: matrix side
  depth : Option Exp := none         -- attrs["depth"]
  block : Option Exp := none         -- attrs["block"].size (pool)
  summed : Option Exp := none        -- mix: values' remaining coordinates, including broadcast keys
  targets : Option Exp := none       -- mix: total_size(attrs["targets"]) (none: no target dims)
  kernel : Option Exp := none        -- shortconv: number of taps
  group : Option Exp := none         -- grouped: number of independent matrices
  support : Option Exp := none       -- grouped: active routed blocks
  batched : Bool := false            -- grouped: inputs carry the group coordinate
  routedGroup : Nat := 0             -- grouped routing: 0 absent, 1 over group, 2 invalid
  routedOutput : Option Exp := none  -- grouped routing over a contracted output dimension
  normalized : Bool := false         -- attrs.get("normalized")
  normalize : Bool := false          -- route: normalise selected scores
  sameInputs : Bool := false         -- op.inputs[0] is op.inputs[1]
  inputSizes : List Exp := []        -- [t.size for t in op.inputs]
  outputSize : Exp := Exp.one        -- op.output.size
  outputName : String := ""          -- op.output.name
  per : String := "coordinate"       -- attrs["per"] (dropout: "coordinate" or "example")
  selects : Bool := false            -- linear: op.inputs[0] is a one-hot graph input (a column lookup)
  slots : List String := []          -- delta_rule: input roles, in input order
  keySize : Option Exp := none       -- delta_rule: key/query channel count
  valueSize : Option Exp := none     -- delta_rule: value channel count
  memory : Option Exp := none        -- delta_rule: effective remembered positions
  erase : Bool := false              -- delta_rule: enable the rank-one erasure
  scalarDecay : Bool := false        -- delta_rule: decay is per head, rather than per key channel
  streamSize : Option Exp := none    -- hyper_residual: number of streams
  streamAxis : String := ""         -- hyper_residual: the stream axis's name
  featureSize : Option Exp := none   -- hyper_residual: coordinates per stream
  defect : Option Exp := none        -- hyper_residual: scale of the mixing's column-sum shortfall (none: exact)

/-- What the rules read from the context: the channel, the assumptions, the resolved multiplier
    (`ctx.factor(op)`, `none` if the op has no `factor` attr) and the norm's input scale `exact` (which evaluation's
    `ctx.saturate` reads). `require_le` and `emit` are the effects of `RuleM`. -/
structure Ctx where
  assumptions : Assumptions := {}
  channel : String := "shared"
  factor : Option Exp := none
  exact : Option Exp := none
  deviationAxis : String := ""
  deviation : Option Exp := none

/-- Executable stated coherence policy. Graph structure supplies only the tied/untied selector. -/
def depthCoherencePolicy (channel : String) (tied : Bool) : String :=
  if channel == "shared" || channel == "local" || channel == "prop_grown" || channel == "deviation" ||
      (tied && channel == "prop") then "aligned"
  else "independent"

def opDepthCoherencePolicy (op : OpInfo) (a : Assumptions) (channel : String) : String :=
  depthCoherencePolicy channel (a.depthTied.contains op.outputName)

theorem untiedPropPolicyEvaluatesIndependent : depthCoherencePolicy "prop" false = "independent" := by decide
theorem tiedPropPolicyEvaluatesAligned : depthCoherencePolicy "prop" true = "aligned" := by decide

/-- Digits to a natural number (`none`: empty or a non-digit); structural, so the kernel evaluates it. -/
def parseNatChars : List Char → Option Nat
  | [] => none
  | cs => cs.foldl (fun acc c => acc.bind fun n =>
      if c.isDigit then some (10 * n + (c.toNat - '0'.toNat)) else none) (some 0)

def parseIntChars : List Char → Option Int
  | '-' :: cs => (parseNatChars cs).map fun n => -(n : Int)
  | cs => (parseNatChars cs).map fun n => (n : Int)

/-- Split at the first '/'. -/
def splitSlash : List Char → List Char × Option (List Char)
  | [] => ([], none)
  | '/' :: cs => ([], some cs)
  | c :: cs => let (a, b) := splitSlash cs; (c :: a, b)

/-- `Fraction(s)` for the coherence strings ("1/2", "1", "-3"): an optional '-', digits, optionally '/' and
    nonzero digits (structural recursion over the characters). -/
def parseRat (s : String) : Option Rat :=
  match splitSlash s.toList with
  | (n, none) => (parseIntChars n).map fun n => (n : Rat)
  | (n, some d) => match parseIntChars n, parseNatChars d with
    | some n, some d => if d == 0 then none else some (mkRat n d)
    | _, _ => none

/-- `exponents.mono_max` of a nonempty list (Python's `mono_max` of an empty one is `None`). -/
def maxOf (terms : List Exp) : RuleM Exp := need (Exp.maxList terms) "a term (max of an empty list)"

/-- `rules._prune`: drop terms another term dominates on every axis (of two equal ones, the first is kept). -/
def prune (terms : List Exp) : List Exp :=
  let le (a b : Exp) : Bool := Exp.one.le (b.sub a)
  let idx := (List.range terms.length).zip terms
  idx.filterMap fun (i, t) =>
    if idx.any (fun (j, u) => j != i && le t u && (decide (j < i) || !le u t)) then none else some t

/-- `rules.init_gain`: a sum of `size` independent random terms (the noise term of claims.SUM_OF_MEAN_PLUS_NOISE). -/
def initGain (size : Exp) : Exp := size.smul (SUM_OF_MEAN_PLUS_NOISE.coef 1 "size")

/-- `rules._effective_count`: K_eff of a sum of K = `size` terms. -/
def effectiveCount (size : Exp) (how : String) (dilutedBy : Exp := Exp.one) : RuleM Exp := do
  if how == "aligned" then return size.smul (← EQUICORRELATED_SUM.value "aligned_fraction")
  if how == "independent" then return size.smul (← EQUICORRELATED_SUM.value "independent_fraction")
  let effective ← if how == "diluted" then pure dilutedBy
    else pure (size.smul (← need (parseRat how) s!"a rational coherence, got '{how}'"))
  -- claims.EQUICORRELATED_SUM's reading needs K_eff >= 1 (a correlation c = 1/K_eff <= 1)
  if !(Exp.one.le effective) then throw s!"effective count K_eff < 1 ({how})"
  return effective

/-- `rules.sum_gains` (claims.EQUICORRELATED_SUM). -/
def sumGains (size : Exp) (how : String) (dilutedBy : Exp := Exp.one) : RuleM (List Exp) := do
  let eff ← effectiveCount size how dilutedBy
  return prune (← EQUICORRELATED_SUM.exponent [("size", size), ("effective", eff)])

/-- `rules.aligned_gain`: the single term of `sum_gains`. -/
def alignedGain (size : Exp) (how : String) : RuleM Exp := do
  match ← sumGains size how with
  | [g] => pure g
  | ts => throw s!"aligned_gain: {ts.length} terms"

/-- `rules.update_gains`: RMS-to-RMS gain of an update with unit entries (terms of a max). -/
def updateGains (fi fo : Exp) (how : String) (positions : Exp := Exp.one) (rank : Option Exp := none) :
    RuleM (List Exp) := do
  if how == "flat" then    -- rank min(rank cap, fi, fo): one term per cap
    return prune (← FLAT_UPDATE_ACTION.present [("update", some Exp.one), ("fan_in", some fi),
      ("rank", some (fi.min fo)), ("cap", rank), ("x", some Exp.one)])
  if how == "aligned" then return [fi.smul (ALIGNED_UPDATE_ACTION.coef 0 "fan_in")]
  if how == "sign" then return prune (← SIGN_UPDATE_COHERENCE.exponent [("fan_in", fi), ("positions", positions)])
  if how == "independent" then return [fi.smul (INDEPENDENT_UPDATE_ACTION.coef 0 "fan_in")]
  sumGains fi how positions

/-- `rules._structure`: the parameter's update structure (`dict(structures)`: the last entry of a name wins). -/
def structureOf (op : OpInfo) (a : Assumptions) : RuleM String := do
  let name ← need op.paramName "op.param"
  return match a.structures.reverse.find? (·.1 == name) with
    | some (_, s) => s
    | none => a.updateAlignment

def positionsOf (op : OpInfo) : Exp := op.actionPositions.getD (op.positions.getD Exp.one)

def backwardPositionsOf (op : OpInfo) : Exp := op.backwardActionPositions.getD (positionsOf op)

/-- `primitives.linear._rank`: the cap on the rank of the parameter's "flat" updates (`dict(update_ranks).get`; none: no
    cap; the sentinel `USES_RANK`: this use's hard outer-product count). A parameter is in one of the two lists
    (a Python dict has one entry per name; the test serialises it so). -/
def rankOf (op : OpInfo) (a : Assumptions) : RuleM (Option Exp) := do
  let name ← need op.paramName "op.param"
  if a.usesRank.contains name then return some (op.uses.getD Exp.one)
  return (a.updateRanks.reverse.find? (·.1 == name)).map (·.2)

/-- `rules.parameter_dx_terms`: keep grown-map actions in their own propagation channel and route an
    independently drawn init map back to the init-map channel. -/
def parameterDxTerms (ctx : Ctx) (init grown : List Exp) (decorrelates : Bool) : RuleM (List Exp) := do
  if ctx.channel == "prop" then
    for term in grown do emit "prop_grown" term
    return init
  if ctx.channel == "prop_grown" && decorrelates then
    for term in init do emit "prop" term
    return grown
  return init ++ grown

/-- `op.output.name in (a.init_coherent or ())`. -/
def initCoherent (op : OpInfo) (a : Assumptions) : Bool := (a.initCoherent.getD []).contains op.outputName

/-- `rules.built_share`: the share of the change that op's input has built through its weight's transpose. -/
def shareOf (op : OpInfo) (a : Assumptions) : Option Exp :=
  match a.propagation.shares.find? (·.1 == op.outputName) with
  | some (_, s) => s
  | none => a.propagation.default

/-- `rules.propagation_gain`: RMS-to-RMS gain of a Gaussian W acting on a change of its input, relative to the change:
    max(CLT gain, coherent gain + share) (claims.PROPAGATION_SPLIT), or the CLT gain alone (claims.LINEAR_INIT_FORWARD)
    when no part of the change is built through W^T (`none`). -/
def propagationGain (fi fo : Exp) (share : Option Exp) : RuleM Exp := do
  match share with
  | none => return fi.smul (LINEAR_INIT_FORWARD.coef 0 "fan_in")
  | some t => maxOf (← PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
                                                   ("factor", Exp.one), ("share", t)])

/-- `primitives.depth_read._logit_change`: changes of the learned query's logits. -/
def depthReadLogitChanges (op : OpInfo) (dxs : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) := do
  let gains ← updateGains op.outputSize Exp.one (← structureOf op ctx.assumptions) (positionsOf op)
  let mut out := []
  if let some mu := p.bind (·.mu) then out := out ++ gains.map (mu.add ·)
  let changed := dxs.filterMap id
  let gain ← propagationGain op.outputSize Exp.one (shareOf op ctx.assumptions)
  let init := match p.bind (·.sigma) with
    | none => []
    | some sigma => changed.map fun d => (sigma.add gain).add d
  let grown := match p.bind (·.grown) with
    | none => []
    | some g => gains.flatMap fun u => changed.map fun d => (g.add u).add d
  return out ++ (← parameterDxTerms ctx init grown true)

/-- claims.LINEAR_LOOKUP's `fan_in` constant: the exponent of the number of nonzero terms of a lookup's sum. -/
def lookupFanIn : Rat := ((LINEAR_LOOKUP.constants.find? (·.1 == "fan_in")).map (·.2)).getD 0

/-- `primitives.linear.read_fans`: `Graph.fans` (fan_in, fan_out) as used, with a lookup's (a one-hot graph input's)
    fan-in replaced by the one nonzero term of its sum. -/
def fans (op : OpInfo) : Exp × Exp :=
  let (fi, fo) := if op.transpose then (op.paramFanOut, op.paramFanIn) else (op.paramFanIn, op.paramFanOut)
  if op.selects then (fi.smul lookupFanIn, fo) else (fi, fo)

/-- `rules._l2_shift`. -/
def l2Shift (op : OpInfo) : RuleM Exp := do
  if op.kind == "norm" && op.normKind == "l2" then
    match ← L2_NORM_OUTPUT.exponent [("gain", Exp.one), ("size", ← need op.over "attrs[over]")] with
    | [s] => return s
    | _ => throw "l2 shift: not one term"
  return Exp.one

/-- `rules._norm_output`. -/
def normOutput (op : OpInfo) (p : Option ParamScales) : RuleM Exp := do
  let gain ← match p with
    | some p => need p.sigma "the norm gain's sigma"
    | none => pure Exp.one
  match ← RMS_NORM_OUTPUT.exponent [("gain", gain)] with
  | [out] => return out.add (← l2Shift op)
  | _ => throw "norm output: not one term"

/-- `rules.concat_total`: the largest part's size, which must be one of the parts' sizes. -/
def concatTotal (op : OpInfo) : RuleM Exp := do
  let total ← maxOf op.inputSizes
  if op.inputSizes.contains total then return total
  throw "concat: no part dominates the size"

/-- `rules._concat`: each present part contributes claims.CONCAT_FORWARD's first term. -/
def concat (op : OpInfo) (parts : List (Option Exp)) : RuleM (List Exp) := do
  -- the present parts with their sizes; `concat_total` is computed (and may fail) only if a part is present
  let present := (parts.zip op.inputSizes).filterMap fun (part, size) => part.map fun x => (x, size)
  if present.isEmpty then return []
  let total ← concatTotal op
  let terms ← present.mapM fun (x, size) =>
    CONCAT_FORWARD.present [("a", some x), ("size_a", some size), ("total", some total)]
  return terms.flatten

/-- `rules._sum`: sum of exponents, `none` if any is absent. -/
def sumOpt (parts : List (Option Exp)) : Option Exp :=
  match parts with
  | [] => none
  | p :: ps => ps.foldl (fun acc x => match acc, x with
      | some a, some b => some (a.add b)
      | _, _ => none) p

/-- `rules._keep`. -/
def keep (terms : List (Option Exp)) : List Exp := terms.filterMap id

/-- `rules._pick`: the coherent (training) term or the independent (CLT) one. -/
def pick (terms : List Exp) (a : Assumptions) : RuleM Exp :=
  need (if a.gradientScale == "training" then terms[0]? else terms[1]?) "a picked term"

/-- Whether the sum over copies named `name` has a common part (`Assumptions.copy_common`; underived: every sum does). -/
def copyCommonAt (a : Assumptions) (name : String) : Bool :=
  match a.copyCommon with
  | none => true
  | some l => l.contains name

/-- `rules.pick_copy_sum`: the coherent term of a sum over copies when training has built a common part of the copies'
    gradients (`copyCommonAt`) and the gradient scale is the training one, else the CLT term. -/
def pickCopySum (terms : List Exp) (a : Assumptions) (name : String) : RuleM Exp :=
  need (if copyCommonAt a name && a.gradientScale == "training" then terms[0]? else terms[1]?) "a picked term"

/-- `rules._product_delta` (claims.MUL_DELTA). -/
def productDelta (a da b db : Option Exp) (gain : Exp) : RuleM (List Exp) := do
  let ts ← MUL_DELTA.present [("a", a), ("da", da), ("b", b), ("db", db)]
  return ts.map (·.add gain)

/-- `Route.weights`: a selected score itself, or its scale after division by the selected-score sum. -/
def routeWeights (op : OpInfo) (score : Exp) : RuleM (Exp × Option Exp) := do
  if !op.normalize then return (score, none)
  let terms ← ROUTE_NORMALIZER.exponent [("top", ← need op.top "attrs[top]"), ("score", score)]
  let normalizer ← need terms[0]? "normalizer"
  return (score.sub normalizer, some normalizer)

/-- `rules._residual_factor`. -/
def residualFactor (op : OpInfo) (p : Option ParamScales) (factor : Exp) : RuleM Exp := do
  if op.normalized then
    let p ← need p "the residual's step parameter"
    return factor.add (← need p.sigma "the step's sigma")
  return factor

def nth (xs : List α) (i : Nat) (what : String) : RuleM α := need xs[i]? what

def ctxFactor (ctx : Ctx) : RuleM Exp := need ctx.factor "attrs[factor]"

def bounded (x : Exp) : RuleM Unit := requireLe x Exp.one

def slotParts (op : OpInfo) (values : List α) : List (String × α) := op.slots.zip values

def slot (op : OpInfo) (values : List α) (name : String) : Option α :=
  (slotParts op values).find? (·.1 == name) |>.map (·.2)

def memoryGain (memory : Exp) (how : String) : Exp :=
  memory.smul (DELTA_RULE_READOUT_MOMENT.coef (if how == "aligned" then 0 else 1) "size")

/-- `rules.NOISE_CHANNELS`: the channels of a fresh-per-step perturbation (a dropout mask), as strings
    (`Channel.NOISE`, `Channel.EXAMPLE_NOISE`). -/
def noiseChannels : List String := ["noise", "example_noise"]

/-- `Dropout.noise_channel`: the noise channel the op injects into (per coordinate: `noise`, per example:
    `example_noise`). -/
def dropoutNoiseChannel (op : OpInfo) : String :=
  if op.per == "coordinate" then "noise" else "example_noise"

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
    let gap ← nth (← HYPER_DEPTH_BOUND.exponent [("factor", factor), ("depth", depth), ("write", write),
      ("branch", branch), ("stream", stream)]) 0 "depth bound"
    requireLe gap Exp.one
    return [stream]
  throw s!"NotImplementedError {kind}"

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

/-- `rules.delta`: terms for the change of the output in channel `ctx.channel` (`dxs[i] = none`: input i has no
    change in this channel). -/
def delta (op : OpInfo) (xs : List Exp) (dxs : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) := do
  let a := ctx.assumptions
  let x ← nth xs 0 "xs[0]"
  let dx ← nth dxs 0 "dxs[0]"
  let mu := p.bind (·.mu)
  let kind := op.kind
  if kind == "linear" || kind == "grouped" then
    let (fi, fo) := fans op
    let k ← ctxFactor ctx
    let p ← need p "op.param"
    let updates := (← updateGains fi fo (← structureOf op a) (positionsOf op) (← rankOf op a)).map (·.add k)
    let mut random := sumOpt [p.sigma, some (← propagationGain fi fo (shareOf op a)), dx, some k]
    if ctx.channel == "shared" then
      if let some r := random then
        emit "local" r
        random := none
    let acted ← parameterDxTerms ctx (keep [random]) (keep (updates.map (fun u => sumOpt [p.grown, some u, dx]))) true
    return keep (updates.map (fun u => sumOpt [mu, some u, some x])) ++ acted
  if kind == "bias" then return ← ADD_BOUND.present [("a", dx), ("b", mu)]
  if kind == "act" then
    if let some d := dx then
      if BOUNDED_INPUT.contains op.fn then bounded d
    let claim := if ["softplus", "sqrt_softplus"].contains op.fn then ACT_SOFTPLUS_LIPSCHITZ else ACT_LIPSCHITZ
    return ← claim.present [("dx", dx)]
  if kind == "norm" then
    let xExact ← need ctx.exact "ctx.exact"
    let gain ← normOutput op p
    -- `ctx.saturate(gain + dx - x, gain)`: min(relative change, saturated bound), exact on one axis (on several, the
    -- saturated bound where they are unordered: an upper bound)
    let change := dx.map fun d =>
      let relative := (gain.add d).sub xExact
      if relative.le gain then relative else gain
    return keep [change, mu]
  if kind == "add" then return ← ADD_BOUND.present [("a", dx), ("b", ← nth dxs 1 "dxs[1]")]
  if kind == "gain" then
    let p ← need p "op.param"
    let init ← GAIN_DELTA.presentTerms [0] [("sigma", p.sigma), ("dx", dx)]
    let update ← GAIN_DELTA.presentTerms [1] [("mu", mu), ("x", some x)]
    let grown ← GAIN_DELTA.presentTerms [2] [("grown", p.grown), ("dx", dx)]
    if ctx.channel != "prop" && ctx.channel != "prop_grown" then return init ++ update ++ grown
    return update ++ (← parameterDxTerms ctx init grown false)
  if kind == "lerp" then
    let p ← need p "op.param"
    let db ← nth dxs 1 "dxs[1]"
    let b ← nth xs 1 "xs[1]"
    let direct ← LERP_DELTA.presentTerms [0] [("da", dx)]
    let init ← LERP_DELTA.presentTerms [1, 2] [("da", dx), ("db", db), ("sigma", p.sigma)]
    let update ← LERP_DELTA.presentTerms [3, 4] [("mu", mu), ("a", some x), ("b", some b)]
    let grown ← LERP_DELTA.presentTerms [5, 6] [("da", dx), ("db", db), ("grown", p.grown)]
    if ctx.channel != "prop" && ctx.channel != "prop_grown" then return direct ++ init ++ update ++ grown
    return direct ++ update ++ (← parameterDxTerms ctx init grown true)
  if kind == "offset" then return ← ADD_BOUND.present [("a", dx)]
  if kind == "mul" then return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") Exp.one
  if kind == "scale" then return ← GAIN_FORWARD.present [("sigma", some (← ctxFactor ctx)), ("x", dx)]
  if kind == "rope" then
    match dx with
    | none => return []
    | some d => return ← ROPE_ROTATION.exponent [("x", d)]
  if kind == "stream" then return keep [dx]
  if kind == "reshape" then return ← RESHAPE_FORWARD.present [("x", dx)]
  if kind == "expand" then return ← EXPAND_FORWARD.present [("x", dx)]
  if kind == "concat" then return ← concat op dxs
  if kind == "contract" then
    let gain := (← alignedGain (← need op.over "attrs[over]") a.activationAlignment).add (← ctxFactor ctx)
    return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") gain
  if kind == "softmax" then
    if let some d := dx then bounded d
    match dx with
    | none => return []
    | some d => return ← SOFTMAX_DERIVATIVE.exponent [("v", d), ("keys", ← need op.keys "attrs[keys]")]
  if kind == "attend" then
    let gain ← alignedGain (← need op.keys "attrs[keys]") a.activationAlignment
    return ← productDelta (some x) dx (some (← nth xs 1 "xs[1]")) (← nth dxs 1 "dxs[1]") gain
  if kind == "residual" then
    let streamChange := dx
    let branchChange ← nth dxs 1 "dxs[1]"
    let how := opDepthCoherencePolicy op a ctx.channel
    let overDepth ← sumGains (← need op.depth "attrs[depth]") how Exp.one
    let factor ← ctxFactor ctx
    let k ← residualFactor op p factor
    let own := match mu with
      | none => []
      | some m => overDepth.flatMap fun gain => xs.map fun x' =>
        sumOpt [some factor, some m, some gain, some x']
    -- `rules.grown_response`: the coherently accumulated grown-map action, relative to the incoming stream change
    -- (claims.FORCED_RESPONSE_NEAR_IDENTITY) and the coherent depth sum; it requires the per-block action at most L^-1
    let acted : List (Option Exp) ←
      if ctx.channel == "prop_grown" && how == "aligned" && streamChange.isSome && branchChange.isSome then do
        let stream ← need streamChange "the grown-map response's incoming stream change"
        let perBlock ← need (sumOpt [some k, branchChange]) "the per-block grown-map action"
        let depth ← need op.depth "attrs[depth]"
        requireLe (perBlock.add depth) stream
        let gains ← FORCED_RESPONSE_NEAR_IDENTITY.exponent [("depth", depth), ("per_block", perBlock.sub stream)]
        let coherent ← sumGains depth "aligned"
        pure (gains.map (fun gain => some (stream.add gain)) ++ coherent.map fun gain => some (perBlock.add gain))
      else pure (overDepth.map fun gain => sumOpt [some k, some gain, branchChange])
    return keep ([streamChange] ++ acted ++ own)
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
  if kind == "stop_gradient" then return keep [dx]
  if kind == "keymask" then return ← KEYMASK_RESTRICTION.present [("x", dx)]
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
    for dl in ← depthReadLogitChanges op dxs p ctx do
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
    let mut grownTerms := []
    if let some d := dx then
      if let some grown := p.grown then
        grownTerms := grownTerms ++ [← nth (← SHORTCONV_WINDOW.exponent
          [("sigma", grown), ("taps", taps), ("x", d)]) aligned "grown taps"]
    return update ++ (← parameterDxTerms ctx init grownTerms true)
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
    let gain ← alignedGain (← need op.top "attrs[top]") a.activationAlignment
    let value ← nth xs 1 "xs[1]"
    let scale ← ctxFactor ctx
    return (← productDelta (some weight) dweight (some value) dvalue gain).map (·.add scale)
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
    let deviation := if dMixing.isSome && ctx.deviationAxis == op.streamAxis && ctx.deviation.isSome then
        ctx.deviation.toList
      else trained
    let mixed ← hyperMixed op dMixing deviation trained sources
    let mut grown := []
    for gain in overDepth do
      grown := grown ++ mixed.map (·.add gain)
    return writes ++ (← parameterDxTerms ctx through grown false)
  throw s!"NotImplementedError {kind}"

/-- A pretrained frozen weight (`Param.pretrained`) with a random part: `ParamScales(sigma, None, grown)`, a random part,
    a grown part and no update. -/
def pretrainedShape : Option ParamScales → Bool
  | some ⟨some _, none, some _⟩ => true
  | _ => false

/-- `rules.forward`: the primitive's forward terms, plus, for a pretrained weight with a random part
    (`pretrainedShape`), the primitive's change rule for a live update of the grown part's size (`mu = grown`, the
    random part's `sigma` kept) with no input changing: the grown part acts on the input as an update of that size
    would. The call is made in the shared channel (a parameter update's), whatever channel `ctx` was left in. -/
def forward (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) : RuleM (List Exp) := do
  let terms ← forwardPrim op xs p ctx
  match p with
  | some ⟨some σ, none, some g⟩ =>
    let extra ← delta op xs (xs.map fun _ => none) (some ⟨some σ, some g, none⟩) { ctx with channel := "shared" }
    pure (terms ++ extra)
  | _ => pure terms

/-- `solve._delta_terms`: the delta terms of op's output in every channel, in the order solve runs them (shared,
    local, prop, prop_grown); the parameter is live only in "shared" (`frozen`: no step), and each channel's own terms are
    followed by the terms the other channels' calls emitted to it (a random W rotates a shared change into a local
    one). -/
def deltaChannels (op : OpInfo) (xs : List Exp) (dS dL dP dG : List (Option Exp)) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp × List Exp × List Exp × List Exp) := do
  let before := (← get).emits.length
  let frozen := p.map fun q => ({ q with mu := none } : ParamScales)
  let tS ← delta op xs dS p { ctx with channel := "shared" }
  let tL ← delta op xs dL frozen { ctx with channel := "local" }
  let tP ← delta op xs dP frozen { ctx with channel := "prop" }
  let tG ← delta op xs dG frozen { ctx with channel := "prop_grown" }
  let emitted := (← get).emits.drop before
  let into (c : String) : List Exp := (emitted.filter (·.1 == c)).map (·.2)
  return (tS ++ into "shared", tL ++ into "local", tP ++ into "prop", tG ++ into "prop_grown")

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
  if kind == "reshape" then return somes (← RESHAPE_FORWARD.exponent [("x", g)])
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

/-- `rules.param_activation`: gradient entries of the effective parameter are (output grad) + this. -/
def paramActivation (op : OpInfo) (xs : List Exp) (a : Assumptions) (factor : Exp := Exp.one) : RuleM Exp := do
  if op.kind == "linear" || op.kind == "grouped" then return (← nth xs 0 "xs[0]").add factor
  let _ ← need op.paramName "op.param"
  let copies := op.outputSize.sub op.paramFanOut
  let one := Exp.one
  if op.kind == "bias" then
    return ← pick (← BROADCAST_BACKWARD_SUM.exponent [("copies", copies), ("mean", one), ("noise", one)]) a
  if op.kind == "norm" then
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", ← l2Shift op), ("mean", one),
                                                     ("noise", one)]) a
  if op.kind == "gain" then
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", ← nth xs 0 "xs[0]"), ("mean", one),
                                                     ("noise", one)]) a
  if op.kind == "lerp" then
    let x := (← nth xs 0 "xs[0]").max (← nth xs 1 "xs[1]")
    return ← pick (← GAIN_PARAM_GRADIENT.exponent [("copies", copies), ("x", x), ("mean", one), ("noise", one)]) a
  if op.kind == "residual" then
    let x := (← nth xs 0 "xs[0]").max (← nth xs 1 "xs[1]")
    let activation ← pick (← GAIN_PARAM_GRADIENT.exponent
      [("copies", copies), ("x", x), ("mean", one), ("noise", one)]) a
    return factor.add activation
  if op.kind == "pool" then
    return ← nth (← BLOCK_SOFTMAX_DERIVATIVE.exponent
      [("v", ← nth xs 0 "xs[0]"), ("size", ← need op.block "attrs[block].size")]) 0 "d_bias"
  if op.kind == "depth_read" then
    let n ← need op.depth "the depth stack's sources"
    let weight ← nth (← DEPTHMIX_UNIFORM_WEIGHTS.exponent [("sources", n)]) 0 "weight"
    let values ← maxOf xs
    let training := (values.add (← alignedGain op.outputSize "aligned")).add (← alignedGain n "aligned")
    let init := (values.add (← alignedGain op.outputSize "independent")).add (← alignedGain n "independent")
    return (← pick [training.add weight, init.add weight] a)
  if op.kind == "shortconv" then return ← nth xs 0 "xs[0]"
  if op.kind == "sink_softmax" then
    let keys ← need op.keys "attrs[keys]"
    let weight ← nth (← SINK_SOFTMAX_NORMALISATION.exponent [("keys", keys)]) 0 "weight"
    let common := (← effectiveCount keys (if a.gradientScale == "training" then "aligned" else "independent")).neg.smul (1 / 2)
    return weight.add (← pick (← CONVEX_MEAN_PLUS_NOISE.exponent
      [("size", keys), ("mean", Exp.one.add common), ("noise", Exp.one)]) a)
  throw s!"NotImplementedError {op.kind}"

end TensorEngine.Rules
