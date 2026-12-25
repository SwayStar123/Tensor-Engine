/- The rule model's claim readings and shared gains (`Rules/Claim.lean`, `Rules/Gains.lean`) on any scale algebra, their
   claim reads logged (`RuleMonad`). At `Exp` in `RuleM` each is the original (`Proofs/RuleCheck/Generic.lean`).
   Lean core only. -/
import TensorEngine.Rules.Generic.Monad

namespace TensorEngine.Rules.Generic

open TensorEngine.Rules ScaleAlg RuleMonad Claims

variable {S : Type} {m : Type → Type} [ScaleAlg S] [RuleMonad S m] {α : Type}

def lift (x : Except String α) : m α :=
  match x with
  | .ok a => pure a
  | .error e => throw e

def need (x : Option α) (what : String) : m α :=
  match x with
  | some v => pure v
  | none => throw s!"missing {what}"

def nth (xs : List α) (i : Nat) (what : String) : m α := need xs[i]? what

def oneTerm (terms : List S) : m S :=
  match terms with
  | [t] => pure t
  | _ => throw s!"expected one term, got {terms.length}"

def optTerm (terms : List S) : m (Option S) :=
  match terms with
  | [] => pure none
  | ts => some <$> oneTerm ts

/-- `Claim.termValue`. -/
def termValue (c : Claim) (env : List (String × S)) (term : List (String × Rat)) : Except String S :=
  term.foldlM (init := one) fun acc (name, coef) =>
    if coef == 0 then pure acc
    else match env.find? (fun p => p.1 == name) with
      | some (_, v) => pure (add acc (if coef == 1 then v else smul coef v))
      | none => throw s!"claim {c.name}: no value for input {name}"

/-- `Claim.exponent` of a claim whose terms are those at `indices` of the one it restricts (`Claim.term_indices`). -/
def exponentAt (c : Claim) (indices : List Nat) (env : List (String × S)) : m (List S) := do
  claimRead c (.exponent indices env)
  let out ← lift (c.terms.mapM (termValue c env))
  shifted c indices env out

/-- `Claim.exponent`. -/
def exponent (c : Claim) (env : List (String × S)) : m (List S) :=
  exponentAt c (List.range c.terms.length) env

/-- `rules._present_terms`: the listed (index, term) pairs whose inputs are all present, read as one claim. -/
def presentTerms (c : Claim) (terms : List (Nat × List (String × Rat))) (inputs : List (String × Option S)) :
    m (List S) :=
  let env := inputs.filterMap fun (n, v) => v.map fun x => (n, x)
  let kept := terms.filter fun (_, term) => term.all fun (n, _) => env.any (·.1 == n)
  exponentAt { c with terms := kept.map (·.2) } (kept.map (·.1)) env

/-- `rules._present`. -/
def present (c : Claim) (inputs : List (String × Option S)) : m (List S) :=
  presentTerms c ((List.range c.terms.length).zip c.terms) inputs

/-- `Claim.coef`. -/
def coef (c : Claim) (i : Nat) (name : String) : m Rat := do
  claimRead c .coef
  pure (c.coef i name)

/-- `Claim.value`. -/
def value (c : Claim) (name : String) : m Rat := do
  claimRead c .value
  reader (c.value name)

def maxOf (terms : List S) : m S := do need (← lift (maxList terms)) "a term (max of an empty list)"

/-- Whether another term of `idx` is above term `i` (`t`), the first of two equal ones kept. -/
def dominated (i : Nat) (t : S) : List (Nat × S) → Except String Bool
  | [] => pure false
  | (j, u) :: rest => do
    if j == i then dominated i t rest
    else if !(← ScaleAlg.pruneBelow t u) then dominated i t rest
    else if decide (j < i) then pure true
    else if (← ScaleAlg.pruneBelow u t) then dominated i t rest
    else pure true

def pruneKeep (idx : List (Nat × S)) : List (Nat × S) → Except String (List S)
  | [] => pure []
  | (i, t) :: rest => do
    let drop ← dominated i t idx
    let kept ← pruneKeep idx rest
    return if drop then kept else t :: kept

/-- `rules._prune`. -/
def prune (terms : List S) : m (List S) :=
  let idx := (List.range terms.length).zip terms
  lift (pruneKeep idx idx)

def emitAll (channel : String) : List S → m Unit
  | [] => pure ()
  | t :: ts => do RuleMonad.emit channel t; emitAll channel ts

def requireAll (bound : S) : List S → m Unit
  | [] => pure ()
  | t :: ts => do RuleMonad.requireLe t bound; requireAll bound ts

/-- `rules._effective_count`; the K_eff >= 1 check reads no unknown (an `Affine` is not checked). -/
def effectiveCount (size : S) (how : String) (dilutedBy : S := one) : m S := do
  if how == "aligned" then return smul (← value EQUICORRELATED_SUM "aligned_fraction") size
  if how == "independent" then return smul (← value EQUICORRELATED_SUM "independent_fraction") size
  let effective ← if how == "diluted" then pure dilutedBy
    else pure (smul (← need (parseRat how) s!"a rational coherence, got '{how}'") size)
  if !unknown effective then
    if !(← lift (le one effective)) then throw s!"effective count K_eff < 1 ({how})"
  return effective

/-- `rules.sum_gains`. -/
def sumGains (size : S) (how : String) (dilutedBy : S := one) : m (List S) := do
  let eff ← effectiveCount size how dilutedBy
  prune (← exponent EQUICORRELATED_SUM [("size", size), ("effective", eff)])

/-- A "flat" update's rank setting on the scales (`RankSetting`). -/
inductive Rank (S : Type)
  | cap (R : S)
  | exact (r : S)

def Rank.of : RankSetting → Rank S
  | .cap R => .cap (ofExp R)
  | .exact r => .exact (ofExp r)

def flatCapped (fi fo : S) (cap : Option S) : m (List S) := do
  let rank ← lift (ScaleAlg.min fi fo)
  present FLAT_UPDATE_ACTION [("update", some one), ("fan_in", some fi), ("rank", some rank), ("cap", cap),
    ("x", some one)]

/-- `rules.update_gains`. -/
def updateGains (fi fo : S) (how : String) (positions : S := one) (rank : Option (Rank S) := none) :
    m (List S) := do
  if how == "flat" then
    match rank with
    | some (.exact r) =>
      return ← present FLAT_UPDATE_ACTION [("update", some one), ("fan_in", some fi), ("rank", some r),
        ("cap", none), ("x", some one)]
    | some (.cap R) => return ← prune (← flatCapped fi fo (some R))
    | none => return ← prune (← flatCapped fi fo none)
  if how == "aligned" then return [smul (← coef ALIGNED_UPDATE_ACTION 0 "fan_in") fi]
  if how == "sign" then return ← prune (← exponent SIGN_UPDATE_COHERENCE [("fan_in", fi), ("positions", positions)])
  if how == "independent" then return [smul (← coef INDEPENDENT_UPDATE_ACTION 0 "fan_in") fi]
  sumGains fi how positions

def propagationSplit (fi fo t : S) : m (List S) :=
  exponent PROPAGATION_SPLIT [("sigma", one), ("fan_in", fi), ("fan_out", fo), ("dx", one), ("factor", one),
    ("share", t)]

/-- `rules.propagation_gain`'s stated readings: the split's draw law whenever a part is built, the rest's independence
    over the fan-in unless only the built part is read. -/
def propagationReads (fi : S) (share : Option S) (part : String) : m Unit := do
  if share.isSome then RuleMonad.readUnder (pure ([Stated.splitDrawLaw], none) : m (List String × Option S))
  if part != "built" then
    RuleMonad.readUnder (pure ([Stated.unbuiltChangeIndependence], some fi) : m (List String × Option S))

/-- `rules.propagation_gain`. -/
def propagationGain (fi fo : S) (share : Option S) : m S := do
  propagationReads fi share "whole"
  match share with
  | none => return smul (← coef LINEAR_INIT_FORWARD 0 "fan_in") fi
  | some t => maxOf (← propagationSplit fi fo t)

/-- `rules.update_gains(..., part)`. -/
def updateGainsPart (fi fo : S) (how : String) (positions : S) (rank : Option (Rank S)) (part : String) :
    m (List S) := do
  if part == "whole" then return ← updateGains fi fo how positions rank
  if part != "coherent" && part != "own" then throw s!"unknown update gain part '{part}'"
  if how == "sign" then
    let terms ← exponent SIGN_UPDATE_COHERENCE [("fan_in", fi), ("positions", positions)]
    return (terms.drop (if part == "own" then 1 else 0)).take 1
  if part == "own" then return []
  updateGains fi fo how positions rank

/-- `rules.propagation_gain(..., part)`. -/
def propagationGainPart (fi fo : S) (share : Option S) (part : String) : m (List S) := do
  if part == "whole" then return [← propagationGain fi fo share]
  if part != "built" && part != "clt" then throw s!"unknown propagation gain part '{part}'"
  match share with
  | none =>
    if part == "built" then throw "no part of the change is built through W^T (share None)"
    propagationReads fi share part
    return [smul (← coef LINEAR_INIT_FORWARD 0 "fan_in") fi]
  | some t =>
    propagationReads fi share part
    let terms ← propagationSplit fi fo t
    return (terms.drop (if part == "clt" then 1 else 0)).take 1

/-- `rules.tested_use_stated`: what an update of structure `how` acting on its tested input rests on. -/
def testedUseStated (how : String) (positions fanIn : S) (routed tied : Bool) : List String :=
  if how == "aligned" then [if tied then Stated.copyTiePairing else Stated.updateInputAlignment]
  else if how != "sign" || isOne fanIn then []
  else [Stated.testedUseNoncancellation, Stated.declaredPositions] ++
    (if routed && !isOne positions then [Stated.routedSignCoherence] else [])

end TensorEngine.Rules.Generic
