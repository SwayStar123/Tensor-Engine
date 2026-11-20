/- The rule model's readers of an op and its context (structure, rank, shares, broadcast means, the acting routes) and
   the stated depth-coherence policy. Lean core only. -/
import TensorEngine.Rules.Gains

namespace TensorEngine.Rules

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

/-- `rules._structure`: the parameter's update structure (`dict(structures)`: the last entry of a name wins). -/
def structureOf (op : OpInfo) (a : Assumptions) : RuleM String := do
  let name ← need op.paramName "op.param"
  return match a.structures.reverse.find? (·.1 == name) with
    | some (_, s) => s
    | none => a.updateAlignment

/-- `rules.update_rank`: the rank setting of the parameter's "flat" updates, a cap or the exact rank
    (`dict(update_ranks).get`; none: no cap, and for a lookup use, which reads one column whatever the rank). -/
def rankOf (op : OpInfo) (a : Assumptions) : RuleM (Option RankSetting) := do
  let name ← need op.paramName "op.param"
  if op.selects then return none
  return (a.updateRanks.reverse.find? (·.1 == name)).map (·.2)

/-- `rules.coherent_entry`: the dims (name, size) the op is read coherent along at init (none: `[]`). -/
def coherentEntry (op : OpInfo) (a : Assumptions) : List (String × Exp) :=
  (((a.initCoherent.getD []).find? (·.1 == op.outputName)).map (·.2)).getD []

/-- The summed dims of `coherentEntry` (its averaged count aside). -/
def coherentSummed (op : OpInfo) (a : Assumptions) : List (String × Exp) :=
  (coherentEntry op a).filter (·.1 != averagedCount)

/-- `rules.init_coherent`: the op's sum is read coherent at init along some summed dim. -/
def initCoherent (op : OpInfo) (a : Assumptions) : Bool :=
  !(coherentSummed op a).isEmpty

/-- `rules.coherent_size`: the size of the summed dims the op's sum is read coherent along at init (none: `one`). -/
def coherentSizeOf (op : OpInfo) (a : Assumptions) : Exp :=
  (coherentSummed op a).foldl (fun s d => s + d.2) Exp.one

/-- The op's average is read coherent at init: its entry names its averaged count. -/
def averagedCoherent (op : OpInfo) (a : Assumptions) : Bool :=
  (coherentEntry op a).any (·.1 == averagedCount)

/-- `rules.average_coherence`: aligned where the op's average is read coherent (`averagedCoherent`), else
    `otherwise`. -/
def averageCoherence (op : OpInfo) (a : Assumptions) (otherwise : String) : String :=
  if averagedCoherent op a then "aligned" else otherwise

/-- `vocabulary.VARS["across_overlap"]`: the op's `Assumptions.across_overlaps` entry (none: absent). -/
def acrossOverlapOf (op : OpInfo) (a : Assumptions) : Option Exp :=
  (a.acrossOverlaps.find? (·.1 == op.outputName)).map (·.2)

/-- The overlap read's effective value count, capped by the shared lookup's collision floor. -/
def acrossEffectiveCount (op : OpInfo) (a : Assumptions) (keys : Exp) : RuleM Exp := do
  let eff ← effectiveCount keys a.valueIndependence
  return match op.meanCollision with
    | none => eff
    | some pi => eff.min pi.neg

/-- `rules.built_share`: the share of a change of op's input of exponent `change` built through its weight's transpose:
    min(1, h / c) for a listed size h derived at c, else at c = `change` (`Propagation.share`). -/
def shareOf (op : OpInfo) (a : Assumptions) (change : Exp) : Option Exp :=
  match a.propagation.sizes.find? (·.1 == op.outputName) with
  | some (_, h) =>
    let c := ((a.propagation.derivedAt.find? (·.1 == op.outputName)).map (·.2)).getD change
    h.map fun h => (h - c).min Exp.one
  | none => if a.propagation.whole then some Exp.one else none

/-- `rules.broadcast_mean`: the mean a broadcast parameter sum reads at the op's use (none: exactly zero, or built by
    training alone while the gradient scale is the init one). -/
def broadcastMeanOf (op : OpInfo) (a : Assumptions) : RuleM (Option Exp) :=
  match a.broadcastMeans.find? (·.1 == op.outputName) with
  | none => throw s!"broadcast gradient mean of {op.outputName} was not resolved"
  | some (_, mean, trainingOnly) => pure (if trainingOnly && a.gradientScale == "init" then none else mean)

/-- `vocabulary._dominant_input_size`: the largest input's size, which must be one of the inputs' sizes (`leading`). -/
def dominantInputSize (op : OpInfo) : RuleM Exp := do
  let total ← maxOf op.inputSizes
  if op.inputSizes.contains total then return total
  throw s!"{op.kind} {op.outputName}: no part dominates the size"

/-- Whether the sum over copies named `name` has a common part (`Assumptions.copy_common`; underived: every sum does). -/
def copyCommonAt (a : Assumptions) (name : String) : Bool :=
  match a.copyCommon with
  | none => true
  | some l => l.contains name

/-- `rules.value_change_gains`: the sum gains of an averaged values' change, the more coherent of the alignment's and
    the values' own (value_independence); the generated rules spell it out, `Protocol.answer` queries it. -/
def valueChangeGains (size : Exp) (a : Assumptions) : RuleM (List Exp) := do
  return prune ((← sumGains size a.activationAlignment) ++ (← sumGains size a.valueIndependence))

def nth (xs : List α) (i : Nat) (what : String) : RuleM α := need xs[i]? what

end TensorEngine.Rules
