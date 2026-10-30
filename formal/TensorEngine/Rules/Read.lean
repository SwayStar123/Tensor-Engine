/- The rule model's readers of an op and its context (structure, positions, rank, fans, the norms' output,
   concatenation, multipliers) and the stated depth-coherence policy. Lean core only. -/
import TensorEngine.Rules.Claims.ConcatForward
import TensorEngine.Rules.Claims.L2NormOutput
import TensorEngine.Rules.Claims.LinearLookup
import TensorEngine.Rules.Claims.MulDelta
import TensorEngine.Rules.Claims.RmsNormOutput
import TensorEngine.Rules.Claims.RouteNormalizer
import TensorEngine.Rules.Claims.RoutedEffectivePositions
import TensorEngine.Rules.Gains
import TensorEngine.Rules.Op

namespace TensorEngine.Rules

open Claims

/-- Executable stated coherence policy. Graph structure supplies only the tied/untied selector. -/
def depthCoherencePolicy (channel : String) (tied : Bool) : String :=
  if channel == "shared" || channel == "local" || channel == "deviation" || (tied && channel == "prop") then "aligned"
  else "independent"

def opDepthCoherencePolicy (op : OpInfo) (a : Assumptions) (channel : String) : String :=
  depthCoherencePolicy channel (a.depthTied.contains op.outputName)

theorem untiedPropPolicyEvaluatesIndependent : depthCoherencePolicy "prop" false = "independent" := by decide
theorem tiedPropPolicyEvaluatesAligned : depthCoherencePolicy "prop" true = "aligned" := by decide

/-- `rules._structure`: the parameter's update structure (`dict(structures)`: the last entry of a name wins). -/
def structureOf (op : OpInfo) (a : Assumptions) : RuleM String := do
  let name ← need op.paramName "op.param"
  return match a.structures.reverse.find? (·.1 == name) with
    | some (_, s) => s
    | none => a.updateAlignment

def positionsOf (op : OpInfo) : Exp :=
  match op.actionPositions, op.support, op.supportOver with
  | some p, _, _ => p
  | none, some k, some n =>     -- claims.ROUTED_EFFECTIVE_POSITIONS: max of its terms (term 0 is constant)
    let c := ROUTED_EFFECTIVE_POSITIONS
    ((((op.positions.getD Exp.one).smul (c.coef 1 "positions")).add (k.smul (c.coef 1 "top"))).add
      (n.smul (c.coef 1 "members"))).max Exp.one
  | none, _, _ => op.positions.getD Exp.one

def backwardPositionsOf (op : OpInfo) : Exp := op.backwardActionPositions.getD (positionsOf op)

/-- `primitives.linear._rank`: the cap on the rank of the parameter's "flat" updates (`dict(update_ranks).get`; none: no
    cap; the sentinel `USES_RANK`: this use's hard outer-product count). A parameter is in one of the two lists
    (a Python dict has one entry per name; the test serialises it so). -/
def rankOf (op : OpInfo) (a : Assumptions) : RuleM (Option Exp) := do
  let name ← need op.paramName "op.param"
  if a.usesRank.contains name then return some (op.uses.getD Exp.one)
  return (a.updateRanks.reverse.find? (·.1 == name)).map (·.2)

/-- `primitives.depth_read._logit_change`: changes of the learned query's logits. -/
def depthReadLogitChanges (op : OpInfo) (dxs : List (Option Exp)) (p : Option ParamScales) (a : Assumptions) :
    RuleM (List Exp) := do
  let gains ← updateGains op.outputSize Exp.one (← structureOf op a) (positionsOf op)
  let mut out := []
  if let some mu := p.bind (·.mu) then out := out ++ gains.map (mu.add ·)
  if let some grown := p.bind (·.grown) then
    if dxs.any Option.isSome then out := out ++ gains.map (grown.add ·)
  return out

/-- `op.output.name in (a.init_coherent or ())`. -/
def initCoherent (op : OpInfo) (a : Assumptions) : Bool := (a.initCoherent.getD []).contains op.outputName

/-- `rules.built_share`: the share of the change that op's input has built through its weight's transpose. -/
def shareOf (op : OpInfo) (a : Assumptions) : Option Exp :=
  match a.propagation.shares.find? (·.1 == op.outputName) with
  | some (_, s) => s
  | none => a.propagation.default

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

/-- `rules.value_change_gains`: the sum gains of an averaged values' change, the more coherent of the alignment's and
    the values' own (value_independence). -/
def valueChangeGains (size : Exp) (a : Assumptions) : RuleM (List Exp) := do
  return prune ((← sumGains size a.activationAlignment) ++ (← sumGains size a.valueIndependence))

/-- `rules.averaged_product_delta`: the weights' changes `dws` on the values and on their change with the alignment
    gain, the weights `w` on the values' change with `valueChangeGains` (claims.MUL_DELTA). -/
def averagedProductDelta (w : Exp) (dws : List (Option Exp)) (v : Exp) (dv : Option Exp) (size : Exp)
    (a : Assumptions) : RuleM (List Exp) := do
  let gain ← alignedGain size a.activationAlignment
  let gains ← valueChangeGains size a
  let moved ← dws.mapM fun dw => productDelta none dw (some v) none gain
  let averaged ← MUL_DELTA.present [("a", some w), ("da", none), ("b", some v), ("db", dv)]
  let second ← dws.mapM fun dw => productDelta none dw none dv gain
  return moved.flatten ++ gains.flatMap (fun g => averaged.map (·.add g)) ++ second.flatten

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

/-- `rules.NOISE_CHANNELS`: the channels of a fresh-per-step perturbation (a dropout mask), as strings
    (`Channel.NOISE`, `Channel.EXAMPLE_NOISE`). -/
def noiseChannels : List String := ["noise", "example_noise"]

/-- `Dropout.noise_channel`: the noise channel the op injects into (per coordinate: `noise`, per example:
    `example_noise`). -/
def dropoutNoiseChannel (op : OpInfo) : String :=
  if op.per == "coordinate" then "noise" else "example_noise"

/-- A pretrained frozen weight (`Param.pretrained`) with a random part: `ParamScales(sigma, None, grown)`, a random part,
    a grown part and no update. -/
def pretrainedShape : Option ParamScales → Bool
  | some ⟨some _, none, some _⟩ => true
  | _ => false

end TensorEngine.Rules
