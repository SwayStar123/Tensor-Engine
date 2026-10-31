/- The rule model's shared gains (`rules.sum_gains`, `aligned_gain`, `update_gains`, `propagation_gain`,
   `_effective_count`, `_prune`), read by the forward, change and backward rules. Lean core only. -/
import TensorEngine.Rules.Claims.AlignedUpdateAction
import TensorEngine.Rules.Claims.DeltaRuleReadoutMoment
import TensorEngine.Rules.Claims.EquicorrelatedSum
import TensorEngine.Rules.Claims.FlatUpdateAction
import TensorEngine.Rules.Claims.IndependentUpdateAction
import TensorEngine.Rules.Claims.LinearInitForward
import TensorEngine.Rules.Claims.PropagationSplit
import TensorEngine.Rules.Claims.SignUpdateCoherence
import TensorEngine.Rules.Claims.SumOfMeanPlusNoise
import TensorEngine.Rules.Parse

namespace TensorEngine.Rules

open Claims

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

/-- `rules.propagation_gain`: RMS-to-RMS gain of a Gaussian W acting on a change of its input, relative to the change:
    max(CLT gain, coherent gain + share) (claims.PROPAGATION_SPLIT), or the CLT gain alone (claims.LINEAR_INIT_FORWARD)
    when no part of the change is built through W^T (`none`). -/
def propagationGain (fi fo : Exp) (share : Option Exp) : RuleM Exp := do
  match share with
  | none => return fi.smul (LINEAR_INIT_FORWARD.coef 0 "fan_in")
  | some t => maxOf (← PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
                                                   ("factor", Exp.one), ("share", t)])

/-- `rules.update_gains(..., part)`: "whole", or a sign update's coherent / own term (claims.SIGN_UPDATE_COHERENCE terms
    0 / 1); any other structure is read whole as coherent, with no own part. -/
def updateGainsPart (fi fo : Exp) (how : String) (positions : Exp) (rank : Option Exp) (part : String) :
    RuleM (List Exp) := do
  if part == "whole" then return ← updateGains fi fo how positions rank
  if part != "coherent" && part != "own" then throw s!"unknown update gain part '{part}'"
  if how == "sign" then
    let terms ← SIGN_UPDATE_COHERENCE.exponent [("fan_in", fi), ("positions", positions)]
    return (terms.drop (if part == "own" then 1 else 0)).take 1
  if part == "own" then return []
  updateGains fi fo how positions rank

/-- `rules.propagation_gain(..., part)`: "whole" (one term), or the built ("built", needs a share) or CLT ("clt")
    term. -/
def propagationGainPart (fi fo : Exp) (share : Option Exp) (part : String) : RuleM (List Exp) := do
  if part == "whole" then return [← propagationGain fi fo share]
  if part != "built" && part != "clt" then throw s!"unknown propagation gain part '{part}'"
  match share with
  | none =>
    if part == "built" then throw "no part of the change is built through W^T (share None)"
    return [fi.smul (LINEAR_INIT_FORWARD.coef 0 "fan_in")]
  | some t =>
    let terms ← PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
                                           ("factor", Exp.one), ("share", t)]
    return (terms.drop (if part == "clt" then 1 else 0)).take 1

def memoryGain (memory : Exp) (how : String) : Exp :=
  memory.smul (DELTA_RULE_READOUT_MOMENT.coef (if how == "aligned" then 0 else 1) "size")

end TensorEngine.Rules
