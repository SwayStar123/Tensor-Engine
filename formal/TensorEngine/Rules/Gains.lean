/- The rule model's shared gains (`rules.sum_gains`, `aligned_gain`, `update_gains`, `propagation_gain`,
   `_effective_count`, `_prune`), read by the forward, change and backward rules, and the equal readings of the
   claims a flag's two arms name. Lean core only. -/
import TensorEngine.Rules.Claims.AddForward
import TensorEngine.Rules.Claims.AddOrthogonalParts
import TensorEngine.Rules.Claims.AlignedUpdateAction
import TensorEngine.Rules.Claims.EquicorrelatedSum
import TensorEngine.Rules.Claims.FlatUpdateAction
import TensorEngine.Rules.Claims.IndependentUpdateAction
import TensorEngine.Rules.Claims.LinearIndependentInput
import TensorEngine.Rules.Claims.LinearInitForward
import TensorEngine.Rules.Claims.PropagationSplit
import TensorEngine.Rules.Claims.ResidualForward
import TensorEngine.Rules.Claims.ResidualUncorrelatedWrites
import TensorEngine.Rules.Claims.SignUpdateCoherence
import TensorEngine.Rules.Claims.SumOfMeanPlusNoise
import TensorEngine.Rules.Op
import TensorEngine.Rules.Parse

namespace TensorEngine.Rules

open Claims

/-- claims.LINEAR_INDEPENDENT_INPUT reads as claims.LINEAR_INIT_FORWARD (the same terms): the linear forward rule's
    `independent_draw` arms agree, so a proof about one reads the other. -/
@[simp high] theorem linearIndependentInput_exponent (σ f x k : Exp) :
    LINEAR_INDEPENDENT_INPUT.exponent [("sigma", σ), ("fan_in", f), ("x", x), ("factor", k)]
      = LINEAR_INIT_FORWARD.exponent [("sigma", σ), ("fan_in", f), ("x", x), ("factor", k)] := by
  rfl

/-- claims.ADD_ORTHOGONAL_PARTS reads as claims.ADD_FORWARD (the same terms): the sums' `orthogonal_sum` arms agree. -/
@[simp high] theorem addOrthogonalParts_exponent (a b : Exp) :
    ADD_ORTHOGONAL_PARTS.exponent [("a", a), ("b", b)] = ADD_FORWARD.exponent [("a", a), ("b", b)] := by
  first
  | simp [Claim.exponent, Claim.termValue, ADD_ORTHOGONAL_PARTS, ADD_FORWARD]
  | rfl

/-- claims.RESIDUAL_UNCORRELATED_WRITES reads as claims.RESIDUAL_FORWARD (the same terms): the residual's
    `uncorrelated_writes` arms agree. -/
@[simp high] theorem residualUncorrelatedWrites_exponent (x k d y : Exp) :
    RESIDUAL_UNCORRELATED_WRITES.exponent [("stream", x), ("factor", k), ("depth", d), ("branch", y)]
      = RESIDUAL_FORWARD.exponent [("stream", x), ("factor", k), ("depth", d), ("branch", y)] := by
  first
  | simp [Claim.exponent, Claim.termValue, RESIDUAL_UNCORRELATED_WRITES, RESIDUAL_FORWARD]
  | rfl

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

/-- claims.FLAT_UPDATE_ACTION at rank min(fi, fo), capped by R when there is one. -/
def flatCapped (fi fo : Exp) (cap : Option Exp) : RuleM (List Exp) :=
  FLAT_UPDATE_ACTION.present [("update", some Exp.one), ("fan_in", some fi), ("rank", some (fi.min fo)), ("cap", cap),
    ("x", some Exp.one)]

/-- `rules.update_gains`: RMS-to-RMS gain of an update with unit entries (terms of a max). -/
def updateGains (fi fo : Exp) (how : String) (positions : Exp := Exp.one) (rank : Option RankSetting := none) :
    RuleM (List Exp) := do
  if how == "flat" then
    match rank with
    | some (.exact r) =>    -- the term at rank r (the cap term absent)
      return ← FLAT_UPDATE_ACTION.present [("update", some Exp.one), ("fan_in", some fi), ("rank", some r),
        ("cap", none), ("x", some Exp.one)]
    | some (.cap R) => return prune (← flatCapped fi fo (some R))    -- rank min(R, fi, fo): one term per cap
    | none => return prune (← flatCapped fi fo none)
  if how == "aligned" then return [fi.smul (ALIGNED_UPDATE_ACTION.coef 0 "fan_in")]
  if how == "sign" then return prune (← SIGN_UPDATE_COHERENCE.exponent [("fan_in", fi), ("positions", positions)])
  if how == "independent" then return [fi.smul (INDEPENDENT_UPDATE_ACTION.coef 0 "fan_in")]
  sumGains fi how positions

/-- `rules.propagation_gain`: RMS-to-RMS gain of a Gaussian W acting on a change of its input, relative to the change:
    max(CLT gain, coherent gain + share) (claims.PROPAGATION_SPLIT), or the CLT gain alone
    (claims.LINEAR_INDEPENDENT_INPUT) when no part of the change is built through W^T (`none`). -/
def propagationGain (fi fo : Exp) (share : Option Exp) : RuleM Exp := do
  match share with
  | none => return fi.smul (LINEAR_INDEPENDENT_INPUT.coef 0 "fan_in")
  | some t => maxOf (← PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
                                                   ("factor", Exp.one), ("share", t)])

/-- `rules.update_gains(..., part)`: "whole", or a sign update's coherent / own term (claims.SIGN_UPDATE_COHERENCE terms
    0 / 1); any other structure is read whole as coherent, with no own part. -/
def updateGainsPart (fi fo : Exp) (how : String) (positions : Exp) (rank : Option RankSetting) (part : String) :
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
    return [fi.smul (LINEAR_INDEPENDENT_INPUT.coef 0 "fan_in")]
  | some t =>
    let terms ← PROPAGATION_SPLIT.exponent [("sigma", Exp.one), ("fan_in", fi), ("fan_out", fo), ("dx", Exp.one),
                                           ("factor", Exp.one), ("share", t)]
    return (terms.drop (if part == "clt" then 1 else 0)).take 1

end TensorEngine.Rules
