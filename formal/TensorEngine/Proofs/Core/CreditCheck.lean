/- `#check_credits`: every entry of the credit table (`Generated/Credit.lean`) names theorems that exist, each stating
   exactly its claim's generated statement and using only `propext`, `Classical.choice` and `Quot.sound`; and its side
   is the side the statement's marked form (`Generated/Sides/`, which must unfold to the statement) concludes: exact for
   a marked quantity bounded on both sides under the same binders or equal to a posynomial, lower for one bounded
   below by a nonzero magnitude (also under an `∃`: a witness), else upper. Run by the package root (`TensorEngine.lean`), which imports every claim's
   proofs and marked forms. -/
import Lean
import TensorEngine.Generated.Credit
import TensorEngine.Pinned
import TensorEngine.Serves

namespace TensorEngine.Core.CreditCheck

open Lean Meta Elab Command
open TensorEngine.Generated (Side)

def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- Why `thm` is no proof of `statement` from the standard axioms (`none`: it is one). -/
def fault (thm statement : Name) : CommandElabM (Option String) := do
  let some info := (← getEnv).find? thm | return some s!"no declaration {thm}"
  let .thmInfo _ := info | return some s!"{thm} is not a theorem"
  if !info.type.isConstOf statement then return some s!"{thm} does not state {statement}"
  let axioms ← collectAxioms thm
  return (axioms.find? (!standardAxioms.contains ·)).map fun a => s!"{thm} uses the axiom {a}"

def sideName : Side → String
  | .exact => "exact"
  | .upper => "upper"
  | .lower => "lower"

/-- The quantity `q` of a marked `Pinned.read q`. -/
def marked? (e : Expr) : Option Expr :=
  let e := e.consumeMData
  if e.isAppOfArity ``TensorEngine.Pinned.read 2 then some e.appArg! else none

/-- A numeral's value (`OfNat.ofNat _ n _` or a raw literal). -/
def numeral? (e : Expr) : Option Nat :=
  let e := e.consumeMData
  if e.isAppOfArity ``OfNat.ofNat 3 then e.appFn!.appArg!.rawNatLit? else e.rawNatLit?

/-- A sign-definite form: a monomial (products, quotients and powers of atoms and positive numerals), a posynomial
    (sums of monomials: Theta of its largest monomial) or a magnitude (any nonnegative form). -/
inductive Form
  | monomial
  | posynomial
  | magnitude
  deriving DecidableEq

/-- Heads whose value is a nonnegative atom whatever their arguments (the library's are named unchecked: this module
    imports no Mathlib). -/
def atomHeads : List Name :=
  [`abs, `Norm.norm, ``Nat.cast, `Real.exp, `Real.sqrt, `Real.pi, `TensorEngine.Ops.meanSquare]

/-- Heads summing their last argument, a function: an atom when its body is a magnitude. -/
def sumHeads : List Name := [`Finset.sum, `MeasureTheory.integral]

/-- Types whose values are nonnegative. -/
def nonnegativeTypes : List Name := [`NNReal, `ENNReal]

/-- How many hypotheses `a ≤ e` a nonnegativity chain follows (`0 < B`, `B ≤ D`: `D` is nonnegative). -/
def chainDepth : Nat := 3

/-- The conjuncts of a hypothesis's type. -/
partial def conjuncts (t : Expr) : List Expr :=
  let t := t.consumeMData
  if t.isAppOfArity ``And 2 then conjuncts t.appFn!.appArg! ++ conjuncts t.appArg! else [t]

mutual
/-- Whether a hypothesis in scope (or a conjunct of one) makes `e` nonnegative: `a ≤ e` or `a < e` for a magnitude `a`
    (`0` included, up to `depth` links), or `b ≤ a` or `b < a` for `e = a - b`. -/
partial def nonnegative (depth : Nat) (e : Expr) : MetaM Bool := do
  let difference := if e.isAppOfArity ``HSub.hSub 6 then some (e.getArg! 4, e.getArg! 5) else none
  (← getLCtx).anyM fun d => do
    (conjuncts (← instantiateMVars d.type)).anyM fun t => do
      unless t.isAppOfArity ``LE.le 4 || t.isAppOfArity ``LT.lt 4 do return false
      let (lo, hi) := (t.getArg! 2, t.getArg! 3)
      if difference == some (hi, lo) then return true
      if hi != e then return false
      return numeral? lo == some 0 || (depth > 0 && (← formAt .magnitude (depth - 1) lo))

/-- Whether `e` is a form of kind `form` (`Form`), nonnegativity chains of at most `depth` links. -/
partial def formAt (form : Form) (depth : Nat) (e : Expr) : MetaM Bool := do
  let e := e.consumeMData.headBeta
  if let some n := numeral? e then return n > 0 || form == .magnitude
  if let .fvar x := e then
    if let some v ← x.getValue? then return ← formAt form depth v
  if ← nonnegative depth e then return true
  if let some ty := (← whnfR (← inferType e)).constName? then
    if nonnegativeTypes.contains ty then return true
  let some head := e.getAppFn.constName? | return false
  let args := e.getAppArgs
  let inner := if form == .magnitude then Form.magnitude else .monomial     -- a denominator's or a real power's
  let recur (f : Form) (x : Expr) := formAt f depth x
  if atomHeads.contains head then return true
  if sumHeads.contains head && args.size > 0 then
    return ← lambdaTelescope args.back! fun _ body => recur .magnitude body
  match head, args.size with
  | ``HAdd.hAdd, 6 => return form != .monomial && (← recur form args[4]!) && (← recur form args[5]!)
  | ``HMul.hMul, 6 => return (← recur form args[4]!) && (← recur form args[5]!)
  | ``HDiv.hDiv, 6 => return (← recur form args[4]!) && (← recur inner args[5]!)
  | ``Inv.inv, 3 => recur inner args[2]!
  | ``HPow.hPow, 6 =>
    match numeral? args[5]! with
    | some k => if k % 2 == 0 && k > 0 then return true else recur form args[4]!
    | none => recur inner args[4]!
  | ``Max.max, 4 => return form != .monomial && (← recur form args[2]!) && (← recur form args[3]!)
  | ``ite, 5 => return form == .magnitude && (← recur form args[3]!) && (← recur form args[4]!)
  | ``Min.min, 4 => return form == .magnitude && (← recur form args[2]!) && (← recur form args[3]!)
  | `Finset.prod, 5 => lambdaTelescope args[4]! fun _ body => recur (if form == .magnitude then .magnitude else .monomial) body
  | _, _ => return false
end

/-- Whether `e` is a form of kind `form` (`Form`). -/
def isForm (form : Form) (e : Expr) : MetaM Bool := formAt form chainDepth e

/-- What a marked statement concludes about its marked quantities. -/
structure Found where
  upper : Array Expr := #[]
  lower : Array Expr := #[]
  exact : Bool := false
  ignored : Array String := #[]       -- marked conclusions that pin no side, and why

/-- A conclusion's relation `a ≤ b` (`a < b`, `b ≥ a`, `b > a`) as (a, b, false), or `a = b` as (a, b, true). -/
def relation? (e : Expr) : Option (Expr × Expr × Bool) :=
  let args := e.getAppArgs
  if e.isAppOfArity ``LE.le 4 || e.isAppOfArity ``LT.lt 4 then some (args[2]!, args[3]!, false)
  else if e.isAppOfArity ``GE.ge 4 || e.isAppOfArity ``GT.gt 4 then some (args[3]!, args[2]!, false)
  else if e.isAppOfArity ``Eq 3 then some (args[1]!, args[2]!, true)
  else none

/-- `acc` with the conclusion `a = b` (`equal`) or `a ≤ b` read for the marked side `b` (`a` the other side); under an
    `∃` (`witnessed`) an equation is a lower bound only. -/
def readBelow (acc : Found) (a q : Expr) (equal witnessed : Bool) : MetaM Found := do
  if equal && !witnessed then
    if ← isForm .posynomial a then return { acc with exact := true }
    return { acc with ignored := acc.ignored.push s!"equal to {← ppExpr a}, no posynomial" }
  if (← isForm .magnitude a) && numeral? a != some 0 then return { acc with lower := acc.lower.push q }
  return { acc with ignored := acc.ignored.push s!"bounded below by {← ppExpr a}, no nonzero magnitude" }

/-- The marked conclusions of `e`, past its binders and hypotheses and through `∧`, side markers (`Serves`) and `∃`.
    Under an `∃` (`witnessed`) only a lower bound counts: a witness bounds its supremum from below, never above. -/
partial def scan (e : Expr) (acc : Found) (witnessed := false) : MetaM Found := do
  match e.consumeMData.headBeta with
  | .forallE n t b bi => withLocalDecl n bi t fun x => scan (b.instantiate1 x) acc witnessed
  | .letE n t v b _ => withLetDecl n t v fun x => scan (b.instantiate1 x) acc witnessed
  | e =>
    if e.isAppOfArity ``And 2 then return ← scan e.appArg! (← scan e.appFn!.appArg! acc witnessed) witnessed
    if e.isAppOfArity ``TensorEngine.Serves.upper 1 || e.isAppOfArity ``TensorEngine.Serves.lower 1 then
      return ← scan e.appArg! acc witnessed
    if e.isAppOfArity ``Exists 2 then
      return ← lambdaTelescope e.appArg! fun _ body => scan body acc true
    let some (a, b, equal) := relation? e | return acc
    let mut acc := acc
    if let some q := marked? a then
      acc ← if equal then readBelow acc b q true witnessed
        else if witnessed then pure { acc with ignored := acc.ignored.push "an upper bound under an ∃" }
        else pure { acc with upper := acc.upper.push q }
    if let some q := marked? b then
      acc ← readBelow acc a q equal witnessed
    return acc

/-- The side a marked statement concludes. -/
def sideOfFound (f : Found) : Side :=
  if f.exact || f.upper.any f.lower.contains then .exact else if f.lower.isEmpty then .upper else .lower

/-- The side `statement` concludes: its marked form's (`<statement>_sides`, which must unfold to it), upper without
    one; with what the scan found and why the form is rejected, if it is. -/
def derivedSide (statement : Name) : MetaM (Side × Found × Option String) := do
  let sides := statement.appendAfter "_sides"
  let env ← getEnv
  let some info := env.find? sides | return (.upper, {}, none)
  let some original := env.find? statement | return (.upper, {}, some s!"no declaration {statement}")
  let some value := info.value? | return (.upper, {}, some s!"{sides} is no definition")
  if info.levelParams.length != original.levelParams.length then
    return (.upper, {}, some s!"{sides} and {statement} differ in universe parameters")
  let levels := info.levelParams.map Level.param
  unless ← isDefEq (mkConst sides levels) (mkConst statement levels) do
    return (.upper, {}, some s!"{sides} does not unfold to {statement}")
  let found ← scan value {}
  return (sideOfFound found, found, none)

elab "#check_credits" : command => do
  for c in Generated.credits do
    for (thm, statement) in c.theorems do
      if let some why ← fault thm.toName statement.toName then
        throwError "credit table, {c.claim}: {why}"
    let some (_, statement) := c.theorems.head? | throwError "credit table, {c.claim}: no theorem"
    let (side, found, rejected) ← liftTermElabM (derivedSide statement.toName)
    if let some why := rejected then throwError "credit table, {c.claim}: {why}"
    -- a claim's own lower bound (`Claim.lower`) is credited lower whenever its statement pins at least that side
    let lowerRow := statement.endsWith "_lower" && c.side == .lower && side == .exact
    unless c.side == side || lowerRow do
      throwError "credit table, {c.claim}: credited {sideName c.side}, its marked statement concludes {sideName side}{
        if found.ignored.isEmpty then "" else s!" (ignored: {found.ignored.toList})"}"

/-- `#print_sides`: each marked statement's side, as `side <statement> <side>` lines (read by `tools/claim_kinds.py`). -/
elab "#print_sides" : command => do
  let env ← getEnv
  let marked := env.constants.fold (init := #[]) fun acc name _ =>
    match name with
    | .str parent last =>
      let statement := Name.str parent (last.dropEnd 6).toString
      if last.endsWith "_sides" && env.contains statement then acc.push statement else acc
    | _ => acc
  for statement in marked.qsort Name.lt do
    let (side, found, rejected) ← liftTermElabM (derivedSide statement)
    if let some why := rejected then throwError "{statement}: {why}"
    IO.println s!"side {statement} {sideName side} {found.ignored.toList}"

end TensorEngine.Core.CreditCheck
