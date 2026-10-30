/- The rule model's readers of an op and its context (structure, positions, rank, concatenation, multipliers) and
   the stated depth-coherence policy. Lean core only. -/
import TensorEngine.Rules.Claims.ConcatForward
import TensorEngine.Rules.Claims.MulDelta
import TensorEngine.Rules.Claims.RouteNormalizer
import TensorEngine.Rules.Gains
import TensorEngine.Rules.Op

namespace TensorEngine.Rules

open Claims

/-- `rules.depth_coherence`: the executable stated coherence policy. Graph structure supplies only the tied/untied
    selector. -/
def depthCoherencePolicy (channel : String) (tied : Bool) : String :=
  if channel == "shared" || channel == "local" || channel == "prop_grown" || channel == "deviation" ||
      (tied && channel == "prop") then "aligned"
  else "independent"

def opDepthCoherencePolicy (op : OpInfo) (a : Assumptions) (channel : String) : String :=
  depthCoherencePolicy channel (a.depthTied.contains op.outputName)

theorem untiedPropPolicyEvaluatesIndependent : depthCoherencePolicy "prop" false = "independent" := by decide
theorem tiedPropPolicyEvaluatesAligned : depthCoherencePolicy "prop" true = "aligned" := by decide
theorem propGrownPolicyEvaluatesAligned (tied : Bool) : depthCoherencePolicy "prop_grown" tied = "aligned" := by
  cases tied <;> decide

/-- `rules.acting_routes`: where a parameter map acting on an input change sends its init and grown parts (`none`:
    kept in `channel`). The grown part goes to `prop_grown`; an init map drawn independently per block with mean zero
    (`decorrelates`) to `prop`; a constant init map keeps the incoming channel. -/
def actingRoutes (channel : String) (decorrelates : Bool) : Option String × Option String :=
  if channel == "prop" then (none, some "prop_grown")
  else if channel == "prop_grown" && decorrelates then (some "prop", none)
  else (none, none)

def emitAll (channel : String) : List Exp → RuleM Unit
  | [] => pure ()
  | t :: ts => do emit channel t; emitAll channel ts

/-- `rules.route`: `terms` kept (`to = none`), else emitted to `to` (none kept). -/
def route (to : Option String) (terms : List Exp) : RuleM (List Exp) :=
  match to with
  | none => pure terms
  | some c => do emitAll c terms; return []

/-- `semantics._eval_Acting`: the components (index, terms) of a parameter map acting on an input change, in order;
    those listed in `init` / `grown` are its init / grown parts, routed by `actingRoutes`, the others kept. -/
def actOn (channel : String) (init grown : List Nat) (decorrelates : Bool) (components : List (Nat × List Exp)) :
    RuleM (List Exp) := do
  let (toInit, toGrown) := actingRoutes channel decorrelates
  components.foldlM (init := []) fun out (i, ts) => do
    return out ++ (← route (if init.contains i then toInit else if grown.contains i then toGrown else none) ts)

/-- `rules.parameter_dx_terms`: a hand-written rule's init and grown parts, acted as the two components of `actOn`. -/
def parameterDxTerms (channel : String) (init grown : List Exp) (decorrelates : Bool) : RuleM (List Exp) :=
  actOn channel [0] [1] decorrelates [(0, init), (1, grown)]

/-- `rules._structure`: the parameter's update structure (`dict(structures)`: the last entry of a name wins). -/
def structureOf (op : OpInfo) (a : Assumptions) : RuleM String := do
  let name ← need op.paramName "op.param"
  return match a.structures.reverse.find? (·.1 == name) with
    | some (_, s) => s
    | none => a.updateAlignment

def positionsOf (op : OpInfo) : Exp :=
  match op.actionPositions, op.support, op.supportOver with
  | some p, _, _ => p
  | none, some k, some n =>     -- claims.ROUTED_EFFECTIVE_POSITIONS' terms (term 0 constant), written out: `GenRules.eval_linearPositions`
    -- proves the generated rule equal to this
    Exp.one.max (((Exp.one.add (op.positions.getD Exp.one)).add k).add (n.smul (-1)))
  | none, _, _ => op.positions.getD Exp.one

def backwardPositionsOf (op : OpInfo) : Exp := op.backwardActionPositions.getD (positionsOf op)

/-- `primitives.linear._rank`: the cap on the rank of the parameter's "flat" updates (`dict(update_ranks).get`; none: no
    cap; the sentinel `USES_RANK`: this use's hard outer-product count). A parameter is in one of the two lists
    (a Python dict has one entry per name; the test serialises it so). -/
def rankOf (op : OpInfo) (a : Assumptions) : RuleM (Option Exp) := do
  let name ← need op.paramName "op.param"
  if a.usesRank.contains name then return some (op.uses.getD Exp.one)
  return (a.updateRanks.reverse.find? (·.1 == name)).map (·.2)

/-- `op.output.name in (a.init_coherent or ())`. -/
def initCoherent (op : OpInfo) (a : Assumptions) : Bool := (a.initCoherent.getD []).contains op.outputName

/-- `rules.built_share`: the share of the change that op's input has built through its weight's transpose. -/
def shareOf (op : OpInfo) (a : Assumptions) : Option Exp :=
  match a.propagation.shares.find? (·.1 == op.outputName) with
  | some (_, s) => s
  | none => a.propagation.default

/-- `primitives.depth_read._logit_change`: the query's update, and its init and grown parts on a changed (unit) key. -/
def depthReadLogitChanges (op : OpInfo) (dxs : List (Option Exp)) (p : Option ParamScales) (a : Assumptions) :
    RuleM (List Exp × List Exp × List Exp) := do
  let gains ← updateGains op.outputSize Exp.one (← structureOf op a) (positionsOf op)
  let changed := dxs.any Option.isSome
  let gain ← propagationGain op.outputSize Exp.one (shareOf op a)
  let update := match p.bind (·.mu) with
    | none => []
    | some mu => gains.map (mu.add ·)
  let init := match p.bind (·.sigma) with
    | some sigma => if changed then [sigma.add gain] else []
    | none => []
  let grown := match p.bind (·.grown) with
    | some g => if changed then gains.map (g.add ·) else []
    | none => []
  return (update, init, grown)

/-- `rules.broadcast_mean`: the mean a broadcast parameter sum reads at the op's use (none: exactly zero, or built by
    training alone while the gradient scale is the init one). -/
def broadcastMeanOf (op : OpInfo) (a : Assumptions) : RuleM (Option Exp) :=
  match a.broadcastMeans.find? (·.1 == op.outputName) with
  | none => throw s!"broadcast gradient mean of {op.outputName} was not resolved"
  | some (_, mean, trainingOnly) => pure (if trainingOnly && a.gradientScale == "init" then none else mean)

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
