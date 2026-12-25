/- The monad the generic rule evaluator (`Rules/Generic/Eval.lean`) runs in: the context's effects, and the reads
   `tensor_engine/claims/core.py` logs (claims used / computed / read, regimes, their holds, the `shifted` hook).
   `RuleM` is the instance that logs nothing (`eval`'s monad); `ReadM` models the logs, tied to nothing yet: no theorem
   and no differential check compares its logs with `claims.core`'s (todo R10 step 8, stage 3). Lean core only. -/
import TensorEngine.Rules.Generic.Algebra
import TensorEngine.Rules.Generic.ClaimReads

namespace TensorEngine.Rules

/-- What a read of a claim logs (`claimReadsTable`'s row; a claim not listed logs no regime). -/
structure ClaimReads where
  name : String
  regime : Option String := none
  over : Option String := none
  rests : List String := []
  perUse : Bool := false

def claimReads (name : String) : ClaimReads :=
  match claimReadsTable.find? (·.1 == name) with
  | some (_, regime, over, rests, perUse) => { name, regime, over, rests, perUse }
  | none => { name }

/-- A computing read of a claim: `Claim.exponent` (the term indices read and its inputs), `Claim.coef` or
    `Claim.value`. -/
inductive ReadKind (S : Type)
  | exponent (indices : List Nat) (inputs : List (String × S))
  | coef
  | value

/-- The effects and logged reads of a rule over the scales `S`. -/
class RuleMonad (S : outParam Type) (m : Type → Type) extends Monad m, MonadExceptOf String m where
  requireLe : S → S → m Unit
  emit : String → S → m Unit
  /-- A reader of the op and the assumptions alone: no effect. -/
  reader {α : Type} : RuleM α → m α
  claimRead : Claim → ReadKind S → m Unit
  /-- `claims.core.shifted`'s hook on an exponent reading's terms (the claim's term indices, its inputs, the terms). -/
  shifted : Claim → List Nat → List (String × S) → List S → m (List S)
  /-- `claims.core.read_under` of the regimes and summed count the computation gives (run only where reads are logged). -/
  readUnder : m (List String × Option S) → m Unit
  /-- `semantics._used`: the readings inside are logged only if the result passes `keep`. -/
  used {α : Type} : (α → Bool) → m α → m α
  /-- `claims.core.effect_regimes`. -/
  effect {α : Type} : m α → m α
  /-- `claims.core.requiring`. -/
  requiring {α : Type} : m α → m α
  /-- A `Let`'s value: its readings are held under the name (`semantics._eval_Let`). -/
  letValue {α : Type} : String → m α → m α
  /-- A `Let`: the held readings bound inside are dropped after it. -/
  letScope {α : Type} : m α → m α
  /-- A `Ref`: log the readings held under the name. -/
  refHeld : String → m Unit
  /-- `claims.core.gradient_of`. -/
  gradientOf {α : Type} : Nat → m α → m α
  /-- The context's `saturate(x, cap)` (`ctx.saturate`): the scales' own, or the solver context's exact minimum. -/
  saturated : S → S → m S

instance : RuleMonad Exp RuleM where
  requireLe := requireLe
  emit := emit
  reader x := x
  claimRead _ _ := pure ()
  shifted _ _ _ out := pure out
  readUnder _ := pure ()
  used _ x := x
  effect x := x
  requiring x := x
  letValue _ x := x
  letScope x := x
  refHeld _ := pure ()
  gradientOf _ x := x
  saturated x cap := StateT.lift (ScaleAlg.saturate x cap)

/-- Readings held back: `regimes_read`'s (gradient index, regime) pairs and `claims_used`'s claims. -/
structure HeldReads where
  regimes : List (Option Nat × String) := []
  used : List String := []

def HeldReads.append (a b : HeldReads) : HeldReads := ⟨a.regimes ++ b.regimes, a.used ++ b.used⟩

/-- Which `regimes_read` is open: none, the forward and change one (`inputs` None) or a backward one. -/
inductive RegimeLog
  | closed
  | forward
  | backward (inputs : Nat)

/-- `claims.core.shifted`'s hook: claim name, term indices, inputs, terms and the tags issued so far to the shifted
    terms and the tags issued. -/
structure ReadShift (S : Type) where
  run : String → List Nat → List (String × S) → List S → Nat → Except String (List S × Nat)

/-- The context's effects and `claims.core`'s logs. `log` is what `regimes_read` and `claims_used` yield (the sinks),
    `hold` the innermost open hold (`held_readings`); `computed` and `reads` are never held. -/
structure ReadLog (S : Type) where
  requires : List (S × S) := []
  emits : List (String × S) := []
  log : HeldReads := {}
  hold : Option HeldReads := none
  computed : List String := []
  reads : List (String × List Nat × List (String × S)) := []
  bound : List (String × HeldReads) := []
  gradient : Option Nat := none
  regimes : RegimeLog := .closed
  shift : Option (ReadShift S) := none
  issued : Nat := 0

abbrev ReadM (S : Type) := StateT (ReadLog S) (Except String)

namespace ReadM

variable {S : Type} {α : Type}

/-- `claims.core.log_held`: into the open hold, else the logs. -/
def logHeld (h : HeldReads) : ReadM S Unit :=
  modify fun s => match s.hold with
    | some o => { s with hold := some (o.append h) }
    | none => { s with log := s.log.append h }

/-- `claims.core.held_readings`: the computation's value and the readings it held. -/
def holding (x : ReadM S α) : ReadM S (α × HeldReads) := do
  let outer := (← get).hold
  modify fun s => { s with hold := some {} }
  let a ← x
  let held := (← get).hold.getD {}
  modify fun s => { s with hold := outer }
  return (a, held)

def used (keep : α → Bool) (x : ReadM S α) : ReadM S α := do
  let (a, held) ← holding x
  if keep a then logHeld held
  return a

def effect (x : ReadM S α) : ReadM S α := do
  let outer := (← get).hold
  modify fun s => { s with hold := none }
  let a ← x
  modify fun s => { s with hold := outer }
  return a

/-- Its claims are held out of `claims_used`; its regimes are logged. -/
def requiring (x : ReadM S α) : ReadM S α := do
  let (a, held) ← holding x
  logHeld { regimes := held.regimes }
  return a

def letValue (name : String) (x : ReadM S α) : ReadM S α := do
  let (a, held) ← holding x
  modify fun s => { s with bound := (name, held) :: s.bound }
  return a

def letScope (x : ReadM S α) : ReadM S α := do
  let outer := (← get).bound
  let a ← x
  modify fun s => { s with bound := outer }
  return a

def refHeld (name : String) : ReadM S Unit := do
  match (← get).bound.find? (·.1 == name) with
  | some (_, held) => logHeld held
  | none => pure ()

def gradientOf (index : Nat) (x : ReadM S α) : ReadM S α := do
  let outer := (← get).gradient
  modify fun s => { s with gradient := some index }
  let a ← x
  modify fun s => { s with gradient := outer }
  return a

/-- `claims.core.read_under`: the regimes where the summed count grows, the sum's term moments at every count; in a
    backward, under the gradient index they rest on (fails closed without one where the op has several inputs). -/
def readUnder [ScaleAlg S] (regimes : List String) (over : Option S) : ReadM S Unit := do
  if regimes.isEmpty then return
  let named := (if over.all (!ScaleAlg.isOne ·) then regimes else []) ++ (if over.isSome then [Stated.sumTermMoments] else [])
  match (← get).regimes with
  | .closed => pure ()
  | .forward => logHeld { regimes := named.map (none, ·) }
  | .backward inputs =>
    let index ← match (← get).gradient with
      | none =>
        if inputs > 1 then
          throw s!"a regime read outside gradient_of in the backward of an op with {inputs} inputs"
        else pure 0
      | some i =>
        if i < inputs then pure i
        else throw s!"gradient_of({i}) in the backward of an op with {inputs} inputs"
    logHeld { regimes := named.map (some index, ·) }

def computed (name : String) : ReadM S Unit :=
  modify fun s => { s with computed := s.computed ++ [name] }

/-- `Claim._read_rests`: the premises a read derives (`rests.DERIVED`); one stated per use or op kind is refused. -/
def readRests [ScaleAlg S] (c : ClaimReads) : ReadM S Unit := do
  if c.perUse then throw s!"claim {c.name}: a derived premise is stated where it is used or per op kind"
  readUnder c.rests none

/-- `Claim.exponent` / `coef` / `value`'s logging. -/
def claimRead [ScaleAlg S] (claim : Claim) (read : ReadKind S) : ReadM S Unit := do
  let c := claimReads claim.name
  match read with
  | .exponent indices inputs =>
    logHeld { used := [claim.name] }
    computed claim.name
    if let some regime := c.regime then
      let over ← match c.over with
        | none => pure none
        | some name => match inputs.find? (·.1 == name) with
          | some (_, count) => pure (some count)
          | none => throw s!"claim {claim.name}: no value for its count {name}"
      readUnder [regime] over
    readRests c
    modify fun s => { s with reads := s.reads ++ [(claim.name, indices, inputs)] }
  | .coef =>
    computed claim.name
    if let some regime := c.regime then
      if c.over.isSome then
        if let .closed := (← get).regimes then pure ()
        else throw s!"claim {claim.name}: a coefficient read gives no count to gate its regime on"
      readUnder [regime] none
    readRests c
  | .value =>
    computed claim.name
    readRests c

def shifted (claim : Claim) (indices : List Nat) (inputs : List (String × S)) (out : List S) : ReadM S (List S) := do
  match (← get).shift with
  | none => pure out
  | some shift =>
    let (out, issued) ← StateT.lift (shift.run claim.name indices inputs out (← get).issued)
    modify fun s => { s with issued }
    return out

/-- A reader's value; one that required or emitted is refused. -/
def reader (x : RuleM α) : ReadM S α :=
  match x.run {} with
  | .ok (a, effects) =>
    if effects.requires.isEmpty && effects.emits.isEmpty then pure a else throw "a reader with effects"
  | .error e => throw e

end ReadM

instance {S : Type} [ScaleAlg S] : RuleMonad S (ReadM S) where
  requireLe e bound := modify fun s => { s with requires := s.requires ++ [(e, bound)] }
  emit channel e := modify fun s => { s with emits := s.emits ++ [(channel, e)] }
  reader := ReadM.reader
  claimRead := ReadM.claimRead
  shifted := ReadM.shifted
  readUnder x := do
    let (regimes, over) ← x
    ReadM.readUnder regimes over
  used := ReadM.used
  effect := ReadM.effect
  requiring := ReadM.requiring
  letValue := ReadM.letValue
  letScope := ReadM.letScope
  refHeld := ReadM.refHeld
  gradientOf := ReadM.gradientOf
  saturated x cap := StateT.lift (ScaleAlg.saturate x cap)

namespace ReadShift

variable {S : Type} [ScaleAlg S]

/-- `bound_types.tagging`: each term whose index `cut` lists for the claim gets a fresh axis `?upper<n>` to `power`. -/
def tagging (cut : String → List Nat) (power : Rat) : ReadShift S where
  run name indices _ out issued :=
    let marked := (indices.zip out).foldl (init := ([], issued)) fun (acc, n) (index, t) =>
      if (cut name).contains index then
        (acc ++ [ScaleAlg.add t (ScaleAlg.ofExp (Exp.normalize [(s!"?upper{n}", power)]))], n + 1)
      else (acc ++ [t], n)
    pure marked

/-- `crossover.probe` along `axis`: where `gap` gives the read's crossover gap, `share` > 0 caps every term at the top
    rate minus `share` of it, `share` < 0 raises the top terms by `-share` of it. `gap` is the engine's
    (`crossover.crossovers` of the read, met with the carried kinds), not modelled here. -/
def probe (axis : String) (share : Rat) (gap : String → List (String × S) → Option Rat) : ReadShift S where
  run name _ inputs out issued :=
    match gap name inputs with
    | none => pure (out, issued)
    | some gap => do
      let rates ← out.mapM (ScaleAlg.rate axis)
      let top ← match rates with
        | [] => throw "a probed reading without terms"
        | r :: rs => pure (rs.foldl Max.max r)
      let moved (t : S) (by_ : Rat) : S := ScaleAlg.add t (ScaleAlg.ofExp (Exp.normalize [(axis, by_)]))
      let cap := top - share * gap
      pure ((out.zip rates).map fun (t, rate) =>
        if share < 0 then (if rate == top then moved t (-share * gap) else t)
        else if rate > cap then moved t (cap - rate) else t, issued)

end ReadShift

end TensorEngine.Rules
