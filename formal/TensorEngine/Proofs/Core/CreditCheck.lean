/- `#check_credits`: every entry of the credit table (`Generated/Credit.lean`) names theorems that exist, each stating
   exactly its claim's generated statement and using only `propext`, `Classical.choice` and `Quot.sound`; and its side
   is the side the statement's marked form (`Generated/Sides/`, which must unfold to the statement) concludes (`scan`):
   exact for a marked quantity equal to a posynomial of inputs, or bounded above and below in the same context by
   bounds of the same order (equal bar positive constants, none an `∃` variable that may depend on a scale, `setting`
   variables bar); else upper
   for one bounded above, lower for one bounded below by a strictly positive form. Nothing counts under a premise an
   `∃` variable can make unsatisfiable: dependence is by co-occurrence (a premise relates every variable it mentions).
   A premise unsatisfiable without any `∃` (`z < z → ...`) is the statement review's obligation, not checked here. A
   credited marked statement that pins no side fails. Run by the package root (`TensorEngine.lean`), which imports every
   claim's proofs and marked forms. -/
import Lean
import TensorEngine.Generated.Credit
import TensorEngine.Generated.Rests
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

/-- An order `lo ≤ hi` (`lo < hi`: strict; `≥`, `>` flipped) as (lo, hi, strict). -/
def order? (e : Expr) : Option (Expr × Expr × Bool) :=
  let e := e.consumeMData
  let args := e.getAppArgs
  if e.isAppOfArity ``LE.le 4 then some (args[2]!, args[3]!, false)
  else if e.isAppOfArity ``LT.lt 4 then some (args[2]!, args[3]!, true)
  else if e.isAppOfArity ``GE.ge 4 then some (args[3]!, args[2]!, false)
  else if e.isAppOfArity ``GT.gt 4 then some (args[3]!, args[2]!, true)
  else none

/-- The conjuncts of a hypothesis's type. -/
partial def conjuncts (t : Expr) : List Expr :=
  let t := t.consumeMData
  if t.isAppOfArity ``And 2 then conjuncts t.appFn!.appArg! ++ conjuncts t.appArg! else [t]

/-- Where `scan` is, in the statement of claim `claim`: the binders and assumptions it entered (`ctx`, which two bounds
    must share to pair), the variables of the `∃`s among them (`witnesses`), the proved conjuncts it assumed
    (`proved`), the variables a premise bounds by a witness (`capped`), those an order or equality premise bounds
    otherwise (`bounded`), and those a stated premise pins (`pinned`, `Pinned.setting`). -/
structure Scope where
  claim : String := ""
  ctx : Array Expr := #[]
  witnesses : Array Expr := #[]
  proved : Array Expr := #[]
  capped : Array Expr := #[]
  bounded : Array Expr := #[]
  pinned : Array Expr := #[]

/-- Whether `e` mentions one of `xs`. -/
def mentions (xs : Array Expr) (e : Expr) : MetaM Bool := do
  let e ← instantiateMVars e
  return xs.any fun x => e.containsFVar x.fvarId!

/-- Whether some order among the hypotheses in scope (and their conjuncts; one quantified over values only is
    instantiated) satisfies `k lo hi strict`; an order on a term of an `∃` variable only from a proved conjunct (a
    premise on a witness holds vacuously when the witness is chosen to falsify it). -/
def someOrder (s : Scope) (k : Expr → Expr → Bool → MetaM Bool) : MetaM Bool := do
  for d in ← getLCtx do
    if d.isImplementationDetail || !(← isProp d.type) then continue
    let premise := !s.proved.contains d.toExpr
    for t in conjuncts (← instantiateMVars d.type) do
      let found ← withNewMCtxDepth do
        let (xs, _, body) ← forallMetaTelescopeReducing t
        if ← xs.anyM fun x => do isProp (← inferType x) then return false     -- a premise restricts the order
        (conjuncts body).anyM fun c => do
          let some (lo, hi, strict) := order? c | return false
          if premise && (← mentions s.witnesses hi) then return false
          k lo hi strict
      if found then return true
  return false

/-- Whether `a` and `b` are the same term up to reducible unfolding (instantiating a quantified hypothesis). -/
def sameTerm (a b : Expr) : MetaM Bool := withReducible (isDefEq a b)

/-- A sign-definite form: a monomial (products, quotients and powers of atoms and positive numerals) or a posynomial
    (sums of monomials: Theta of its largest monomial), whose atoms are of inputs (`isInputMonomial`) so that an equation
    to it fixes a scale; or a magnitude (any nonnegative form). -/
inductive Form
  | monomial
  | posynomial
  | magnitude
  deriving DecidableEq

/-- Heads whose value is a nonnegative atom whatever their arguments (the library's are named unchecked: this module
    imports no Mathlib). -/
def atomHeads : List Name :=
  [`abs, `Norm.norm, ``Nat.cast, `NNReal.toReal, `Real.exp, `Real.sqrt, `Real.pi, `TensorEngine.Ops.meanSquare]

/-- Heads whose value is positive whatever their arguments. -/
def positiveHeads : List Name := [`Real.exp, `Real.pi, `Nat.factorial]

/-- Heads positive at a positive argument (their last). -/
def positiveAtHeads : List Name := [``Nat.cast, `NNReal.toReal, `Real.sqrt, `abs, `ENNReal.ofReal]

/-- Heads summing their last argument, a function: an atom when its body is a magnitude, a posynomial when it is one
    and the sum is `summable`. -/
def sumHeads : List Name := [`Finset.sum, `MeasureTheory.integral]

/-- Types whose values are nonnegative. -/
def nonnegativeTypes : List Name := [`NNReal, `ENNReal]

/-- Types whose division and inverse keep a positive value positive. -/
def fieldTypes : List Name := [`Real, `NNReal]

/-- How many hypotheses `a ≤ e` a sign chain follows (`0 < B`, `B ≤ D`: `D` is positive). -/
def chainDepth : Nat := 3

/-- An input: a variable or an applied variable. -/
def isInput (e : Expr) : Bool := e.getAppFn.consumeMData.isFVar

/-- The factors of a product or quotient (numerators, denominators). -/
partial def factors (e : Expr) : Array Expr × Array Expr :=
  let e := e.consumeMData
  if e.isAppOfArity ``HMul.hMul 6 then
    let (a, b) := (factors (e.getArg! 4), factors (e.getArg! 5))
    (a.1 ++ b.1, a.2 ++ b.2)
  else if e.isAppOfArity ``HDiv.hDiv 6 then
    let (a, b) := (factors (e.getArg! 4), factors (e.getArg! 5))
    (a.1 ++ b.2, a.2 ++ b.1)
  else (#[e], #[])

/-- A monomial of inputs of any sign: inputs, positive numerals, and negations, inverses, casts, cardinalities, products,
    quotients and numeral powers of those, and values and projections of inputs (no sum: a sum of signed terms can cancel). -/
partial def isInputMonomial (e : Expr) : MetaM Bool := do
  let e := e.consumeMData.headBeta
  if isInput e || (numeral? e).any (· > 0) then return true
  let some head := e.getAppFn.constName? | return false
  let args := e.getAppArgs
  match head, args.size with
  | ``HMul.hMul, 6 | ``HDiv.hDiv, 6 => return (← isInputMonomial args[4]!) && (← isInputMonomial args[5]!)
  | ``Neg.neg, 3 | ``Inv.inv, 3 | ``Nat.cast, 3 => isInputMonomial args[2]!
  | `NNReal.toReal, 1 | `Finset.card, 2 => isInputMonomial args.back!
  | ``Fin.val, 2 | ``Prod.fst, 3 | ``Prod.snd, 3 => return isInput args.back!     -- a numeral's value wraps
  | ``HPow.hPow, 6 => return (numeral? args[5]!).isSome && (← isInputMonomial args[4]!)
  | _, _ => return false

/-- Whether sum `e` (`sumHeads`) of a posynomial is one: a `Finset.sum` over a domain whose cardinality does not reduce
    to `0`, or an integral against a variable measure or the `volume` of a variable `MeasureSpace` (an integral is `0`
    where its integrand is not integrable: that some admissible measure integrates it is the statement review's
    obligation, as is a premise fixing the measure). -/
def summable (e : Expr) : MetaM Bool := do
  if e.isAppOfArity `Finset.sum 5 then
    try return !(← withTransparency .all (isDefEq (← mkAppM `Finset.card #[e.getArg! 3]) (mkNatLit 0)))
    catch _ => return false
  unless e.isAppOfArity `MeasureTheory.integral 7 do return false
  let μ := (e.getArg! 5).consumeMData
  return μ.getAppFn.isFVar || (μ.isAppOfArity `MeasureTheory.MeasureSpace.volume 2 && μ.appArg!.getAppFn.isFVar)

/-- The head constant of `e`'s type, after reducible unfolding. -/
def typeHead (e : Expr) : MetaM (Option Name) := return (← whnfR (← inferType e)).constName?

/-- Whether `a` is a type, an instance or a proof (an argument no sign depends on). -/
def isStructural (a : Expr) : MetaM Bool := do
  if (← isType a) || (← isProof a) then return true
  return (← isClass? (← inferType a)).isSome

mutual
/-- Whether a hypothesis in scope makes `e` nonnegative: `a ≤ e` or `a < e` for a magnitude `a` (`0` included, up to
    `depth` links), or `b ≤ a` or `b < a` for `e = a - b`. -/
partial def nonnegative (s : Scope) (depth : Nat) (e : Expr) : MetaM Bool := do
  someOrder s fun lo hi _ => do
    if e.isAppOfArity ``HSub.hSub 6 then
      if (← sameTerm hi (e.getArg! 4)) && (← sameTerm lo (e.getArg! 5)) then return true
    unless ← sameTerm hi e do return false
    let lo ← instantiateMVars lo
    return numeral? lo == some 0 || (depth > 0 && (← formAt s .magnitude (depth - 1) lo))

/-- Whether `e` is a form of kind `form` (`Form`), sign chains of at most `depth` links. -/
partial def formAt (s : Scope) (form : Form) (depth : Nat) (e : Expr) : MetaM Bool := do
  let e := e.consumeMData.headBeta
  if let some n := numeral? e then return n > 0 || form == .magnitude
  let atom := form == .magnitude || (← isInputMonomial e)
  if atom && (← nonnegative s depth e) then return true
  if let some ty ← typeHead e then
    if atom && nonnegativeTypes.contains ty then return true
  let some head := e.getAppFn.constName? | return false
  let args := e.getAppArgs
  let inner := if form == .magnitude then Form.magnitude else .monomial     -- a denominator's or a real power's
  let recur (f : Form) (x : Expr) := formAt s f depth x
  if atomHeads.contains head then     -- a square root only of a posynomial (of a negative it is `0`)
    return form == .magnitude || (← args.allM fun a => do
      return (← isStructural a) || (head != `Real.sqrt && (← isInputMonomial a)) || (← recur .posynomial a))
  if sumHeads.contains head && args.size > 0 then
    if form != .magnitude && !(← summable e) then return false
    return ← lambdaTelescope args.back! fun _ body => recur (if form == .magnitude then .magnitude else .posynomial) body
  match head, args.size with
  | ``HAdd.hAdd, 6 => return form != .monomial && (← recur form args[4]!) && (← recur form args[5]!)
  | ``HMul.hMul, 6 => return (← recur form args[4]!) && (← recur form args[5]!)
  | ``HDiv.hDiv, 6 => return (← recur form args[4]!) && (← recur inner args[5]!)
  | ``Inv.inv, 3 => recur inner args[2]!
  | ``HPow.hPow, 6 =>
    match numeral? args[5]! with
    | some k =>
      if k % 2 == 0 && k > 0 then     -- an even power of a product of signed monomials of inputs and forms
        let (num, den) := factors args[4]!
        return form == .magnitude || (← (num ++ den).allM fun x => do return (← isInputMonomial x) || (← recur form x))
      else recur form args[4]!
    | none => recur inner args[4]!
  | ``Max.max, 4 => return form != .monomial && (← recur form args[2]!) && (← recur form args[3]!)
  | ``ite, 5 => return form == .magnitude && (← recur form args[3]!) && (← recur form args[4]!)
  | ``Min.min, 4 => return form == .magnitude && (← recur form args[2]!) && (← recur form args[3]!)
  | `Finset.prod, 5 => lambdaTelescope args[4]! fun _ body => recur (if form == .magnitude then .magnitude else .monomial) body
  | _, _ => match ← unfoldDefinition? e with     -- another definition is unfolded
    | some e => recur form e
    | none => return false
end

/-- Whether `e` is a form of kind `form` (`Form`). -/
def isForm (s : Scope) (form : Form) (e : Expr) : MetaM Bool := formAt s form chainDepth e

/-- Whether `e` is strictly positive: a positive numeral, an atom positive by a hypothesis (`0 < a`, or `b ≤ a` for a
    positive `b`, up to `depth` links), a positive head, or products, sums (one positive, the rest nonnegative),
    maxima, quotients and powers of those (a quotient, inverse or real power only in ℝ or ℝ≥0, where they keep a
    positive value positive); another definition is unfolded. -/
partial def positive (s : Scope) (depth : Nat) (e : Expr) : MetaM Bool := do
  let e := e.consumeMData.headBeta
  if let some n := numeral? e then return n > 0
  if ← someOrder s fun lo hi strict => do
      unless ← sameTerm hi e do return false
      let lo ← instantiateMVars lo
      if strict && (numeral? lo == some 0 || (depth > 0 && (← formAt s .magnitude (depth - 1) lo))) then return true
      return depth > 0 && (← positive s (depth - 1) lo) then
    return true
  let some head := e.getAppFn.constName? | return false
  let args := e.getAppArgs
  let field := fieldTypes.contains ((← typeHead e).getD .anonymous)
  if positiveHeads.contains head then return true
  if positiveAtHeads.contains head && args.size > 0 then return ← positive s depth args.back!
  if head == `Real.log && args.size == 1 && args[0]!.isAppOfArity ``HAdd.hAdd 6 && numeral? (args[0]!.getArg! 4) == some 1 then
    return ← positive s depth (args[0]!.getArg! 5)      -- the log of one plus a positive
  let recur := positive s depth
  match head, args.size with
  | ``HMul.hMul, 6 => return (← recur args[4]!) && (← recur args[5]!)
  | ``HAdd.hAdd, 6 =>
    return ((← recur args[4]!) && (← isForm s .magnitude args[5]!)) ||
      ((← recur args[5]!) && (← isForm s .magnitude args[4]!))
  | ``Max.max, 4 => return (← recur args[2]!) || (← recur args[3]!)
  | ``HDiv.hDiv, 6 => return field && (← recur args[4]!) && (← recur args[5]!)
  | ``Inv.inv, 3 => return field && (← recur args[2]!)
  | ``HPow.hPow, 6 => return (field || (← typeHead args[5]!) == some ``Nat) && (← recur args[4]!)
  | _, _ => match ← unfoldDefinition? e with
    | some e => recur e
    | none => return false

/-- A bound on a marked quantity, closed over its scope's `ctx`: the quantity and the bound's factors bar positive
    constants (numerators, denominators); a lower one counts alone only when strictly `positive`; an equality is exact,
    and two bounds pair, only when the factors `fix` a scale. -/
structure Bound where
  q : Expr
  num : Array Expr
  den : Array Expr
  positive : Bool := true
  fixes : Bool

/-- What a marked statement concludes about its marked quantities. -/
structure Found where
  upper : Array Bound := #[]
  lower : Array Bound := #[]
  exact : Bool := false
  ignored : Array String := #[]       -- marked conclusions that pin no side, and why

/-- Whether conjunct `c` confines `x` to finitely many values: a disjunction of equations of `x` to closed terms. -/
partial def confines (x c : Expr) : Bool :=
  let c := c.consumeMData
  let closed (e : Expr) := !e.hasFVar && !e.hasMVar
  if c.isAppOfArity ``Or 2 then confines x c.appFn!.appArg! && confines x c.appArg!
  else if c.isAppOfArity ``Eq 3 then
    let (a, b) := ((c.getArg! 1).consumeMData, (c.getArg! 2).consumeMData)
    (a == x && closed b) || (b == x && closed a)
  else false

/-- Whether a value of type `t` can be a scale: anything but a proof or a value of a closed finite type (a witness is
    then a maximum over its values; `Finite` is looked up by name, so without Mathlib every type is numeric). -/
def numeric (t : Expr) : MetaM Bool := do
  if (← isProp t) then return false
  if t.hasFVar then return true
  try return (← synthInstance? (← mkAppM `Finite #[t])).isNone catch _ => return true

/-- The value an equation `c` gives `x`, as `e = x` or `e = some x`. -/
def determines (x c : Expr) : Option Expr :=
  let c := c.consumeMData
  let is (e : Expr) := let e := e.consumeMData
    e == x || (e.isAppOfArity ``Option.some 2 && e.appArg!.consumeMData == x)
  if !c.isAppOfArity ``Eq 3 then none
  else if is (c.getArg! 2) then some (c.getArg! 1) else if is (c.getArg! 1) then some (c.getArg! 2) else none

/-- Whether variable `x` is a setting, fixed along the scaling axes: a stated premise pins it (`Scope.pinned`), its
    type is not `numeric`, a premise in scope `confines` it to closed values, or one `determines` it from settings. -/
def setting (s : Scope) (x : Expr) : MetaM Bool := do
  let premises ← (← getLCtx).foldlM (init := #[]) fun acc d => do
    if d.isImplementationDetail || !(← isProp d.type) then return acc
    return acc ++ (conjuncts (← instantiateMVars d.type)).toArray
  let vars := (← getLCtx).foldl (init := #[]) fun acc d => if d.isImplementationDetail then acc else acc.push d.toExpr
  let mut fixed ← vars.filterM fun v => do
    return s.pinned.contains v || !(← numeric (← inferType v)) || premises.any (confines v)
  let mut grown := true
  while grown && !fixed.contains x do
    grown := false
    for v in vars do
      if !fixed.contains v && premises.any (fun c => (determines v c).any fun e =>
          !e.hasMVar && (collectFVars {} e).fvarIds.all fun i => fixed.contains (.fvar i)) then
        fixed := fixed.push v
        grown := true
  return fixed.contains x

/-- The factors of `b` that are not positive constants (numerators, denominators), for a bound on `q`: a constant is
    positive and mentions only `∃` variables and variables bound before every variable of `q` and of their types (the
    parameters the bound's constants may depend on), and none of its `∃` variables is bound after a variable of `q`, or
    one a binder type relates it to (`relates`, transitively, not through a `setting`), that is neither a function nor
    a setting (a scale: such a witness may absorb it; a function is a configuration, a setting is fixed). -/
def orderFactors (s : Scope) (q b : Expr) : MetaM (Array Expr × Array Expr) := do
  let mut premises := #[]
  for d in ← getLCtx do
    if !d.isImplementationDetail then premises := premises ++ conjuncts (← instantiateMVars d.type)
  -- the variables of `q` and of their types (`aliases`: and those a binder type mentioning one of them, bar a
  -- setting, mentions)
  let close (aliases : Bool) : MetaM (Array Expr) := do
    let mut vars := #[]
    let mut todo := #[← instantiateMVars q]
    while h : todo.size > 0 do
      let e := todo.back
      todo := todo.pop
      for x in s.ctx do
        if e.containsFVar x.fvarId! && !vars.contains x && !s.witnesses.contains x then
          vars := vars.push x
          todo := todo.push (← instantiateMVars (← inferType x))
          if aliases && !(← setting s x) then
            todo := todo ++ premises.filter (·.containsFVar x.fvarId!)
    return vars
  let vars ← close false
  let first := (vars.filterMap s.ctx.idxOf?).foldl min s.ctx.size
  let parameters := s.witnesses ++ s.ctx.extract 0 first
  let constant (x : Expr) : MetaM Bool := do
    return !(← instantiateMVars x).hasAnyFVar (fun v => !parameters.contains (.fvar v)) && (← positive s chainDepth x)
  let (num, den) := factors b
  let index (x : Expr) := (s.ctx.idxOf? x).getD s.ctx.size
  let scales ← (← close true).filterM fun v => do return !(← whnf (← inferType v)).isForall && !(← setting s v)
  let tied (x : Expr) : MetaM Bool := s.witnesses.anyM fun w => do
    return scales.any (index · < index w) && (← mentions #[w] x)
  let keep (x : Expr) : MetaM Bool := return !(← constant x) || (← tied x)
  return (← num.filterM keep, ← den.filterM keep)

/-- `b` as a `Bound` on `q` (`orderFactors`); its factors fix a scale when each is free of `∃` variables and a
    posynomial or a monomial of inputs (a product fixes the scale whatever its factors' signs, a sum only without
    cancellation). -/
def bound (s : Scope) (q b : Expr) (positive := true) : MetaM Bound := do
  let (num, den) ← orderFactors s q b
  let fixes ← (num ++ den).allM fun x => do
    return !(← mentions s.witnesses x) && ((← isInputMonomial x) || (← isForm s .posynomial x))
  return { q := ← mkLambdaFVars s.ctx q, num := ← num.mapM (mkLambdaFVars s.ctx),
           den := ← den.mapM (mkLambdaFVars s.ctx), positive, fixes }

/-- `acc` with the conclusion that the marked `q` is at most `other` (`upper`), at least it, or equal to it (`equal`:
    exact when `other`'s factors fix a scale, `Bound`). Ignored
    when `other` mentions `q`, or when `q` mentions an `∃` variable (a witness bounds neither the quantity at the
    engine's configuration nor, from above, its supremum). -/
def read (s : Scope) (acc : Found) (q other : Expr) (upper equal : Bool) : MetaM Found := do
  let skip (why : String) := pure { acc with ignored := acc.ignored.push why }
  if (← instantiateMVars other).find? (· == q) |>.isSome then return ← skip "bounded by itself"
  if ← mentions s.witnesses q then return ← skip "about an ∃-bound variable"
  if upper || equal then
    let b ← bound s q other
    let acc := { acc with upper := acc.upper.push b }
    if !equal then return acc
    if b.fixes then return { acc with exact := true }
    return { acc with ignored := acc.ignored.push s!"equal to {← ppExpr other}, no posynomial of inputs" }
  let strict ← positive s chainDepth other
  let acc := { acc with lower := acc.lower.push (← bound s q other strict) }
  if strict then return acc
  return { acc with ignored := acc.ignored.push s!"bounded below by {← ppExpr other}, not strictly positive: it pairs only" }

/-- `s` with `x` entered (`witness`: an `∃` variable). -/
def Scope.enter (s : Scope) (x : Expr) (witness := false) : Scope :=
  { s with ctx := s.ctx.push x, witnesses := if witness then s.witnesses.push x else s.witnesses }

/-- `k` on the variable and body of a predicate (eta-expanded). -/
def binder (p : Expr) (k : Expr → Expr → MetaM α) : MetaM α := do
  lambdaBoundedTelescope (← etaExpand p) 1 fun xs body => k xs[0]! body

/-- Whether type `α` has no maximum. -/
def unbounded (α : Expr) : MetaM Bool := do
  try return (← synthInstance? (← mkAppOptM `NoMaxOrder #[α, none])).isSome catch _ => return false

/-- Whether `atTop` on type `α` is a proper filter: `α` is nonempty, directed and without maximum. -/
def directed (α : Expr) : MetaM Bool := do
  let has (c : Name) : MetaM Bool := do try return (← synthInstance? (← mkAppM c #[α])).isSome catch _ => return false
  return (← unbounded α) && (← has `Nonempty) && (← has `SemilatticeSup)

/-- The variables premise `t` bounds by an `∃` variable `w` (`none`: it bounds something else), when no choice of `w`
    leaves it unsatisfiable alone: `w ≤ e` in a type without maximum, for `e` a variable bound after `w` (or its cast,
    or it applied to terms of variables bound before `w`), or `v ≤ w` (not strict: `0 < v < w` can be empty) for a
    variable `v` and a positive `w`; under an `ite` on a condition free of `∃` variables and of the variables it
    bounds. -/
partial def threshold (s : Scope) (t : Expr) : MetaM (Option (Array Expr)) := do
  let t := t.consumeMData
  if t.isAppOfArity ``ite 5 then
    if ← mentions s.witnesses (t.getArg! 1) then return none
    let (some a, some b) := (← threshold s (t.getArg! 3), ← threshold s (t.getArg! 4)) | return none
    return if ← mentions (a ++ b) (t.getArg! 1) then none else some (a ++ b)
  let some (lo, hi, strict) := order? t | return none
  let (lo, hi) := (lo.consumeMData, hi.consumeMData)
  let witness (x : Expr) := s.witnesses.contains x
  let some j := s.ctx.idxOf? lo | return none
  if witness lo then     -- `e` a later variable, applied to earlier terms, or its cast
    let later := s.ctx.extract (j + 1) s.ctx.size
    let e := if hi.isAppOfArity ``Nat.cast 3 then hi.appArg!.consumeMData else hi
    let some v := later.find? (· == e.getAppFn) | return none
    if witness v then return none
    if ← e.getAppArgs.anyM (mentions (later ++ s.witnesses)) then return none
    return if ← unbounded (← inferType hi) then some #[v] else none
  let some i := s.ctx.idxOf? hi | return none
  return if witness hi && !strict && i < j && (← positive s chainDepth hi) then some #[lo] else none

/-- The variables binder type `t` relates (co-occurrence: each conjunct relates every variable it mentions), bar a
    conjunct that only signs a variable (`0 < v`, `0 ≤ v`). -/
def relates (s : Scope) (t : Expr) : MetaM (Array Expr) := do
  let signs (c : Expr) := (order? c).any fun (lo, hi, _) => numeral? lo == some 0 && s.ctx.contains hi.consumeMData
  return (conjuncts (← instantiateMVars t)).foldl (init := #[]) fun acc c =>
    if signs c then acc else acc ++ s.ctx.filter (c.containsFVar ·.fvarId!)

/-- Whether type `t` is the one `names` spell: its head constant, then each explicit argument's (instances and
    implicit arguments left to elaboration), e.g. `MeasureTheory.Measure Real`. -/
def spells (t : Expr) : List String → MetaM Bool
  | [] => return false
  | head :: args => do
    let t ← whnfR t
    unless t.getAppFn.constName?.map toString == some head do return false
    let info ← getFunInfoNArgs t.getAppFn t.getAppNumArgs
    let explicit := (t.getAppArgs.zip info.paramInfo).filterMap fun (a, i) => if i.isExplicit then some a else none
    return explicit.size == args.length &&
      (explicit.toList.zip args).all fun (a, n) => a.getAppFn.constName?.map toString == some n && a.getAppNumArgs == 0

/-- The premise and type of a `Pinned.setting` binder type. -/
def pinning? (t : Expr) : Option (String × Expr) :=
  let t := t.consumeMData
  match t.isAppOfArity ``TensorEngine.Pinned.setting 2, t.appFn!.appArg!.consumeMData with
  | true, .lit (.strVal premise) => some (premise, t.appArg!)
  | _, _ => none

/-- The marked conclusions of `e`, past its binders, hypotheses, `∃`s, lets (substituted) and `∀ᶠ _ in atTop`, and
    through `∧` (whose left conjunct is a hypothesis for the right one: both are proved) and side markers (`Serves`).
    Nothing under a binder whose type mentions an `∃` variable counts, unless it is a `threshold` on variables no other
    binder type `relates` (the witness could empty it); a `∀ᶠ` variable is a threshold's (`∃ T, ∀ t ≥ T`), in a
    nonempty directed type without maximum. A `∀` binder of type `Pinned.setting premise α` is pinned when the claim's
    readings rest on `premise` (`Generated.rests`: the engine states it wherever it reads the claim, and the certificate
    checker refuses a row where it is not stated) and `premise` pins values of `α` (`spells`, `Generated.pins`); any other
    is refused. -/
partial def scan (e : Expr) (acc : Found) (s : Scope := {}) : MetaM Found := do
  match e.consumeMData.headBeta with
  | .forallE n t b bi => do
    let pinned ← match pinning? t with
      | none => pure false
      | some (premise, α) =>
        unless Generated.rests.contains (s.claim, premise) do
          throwError "{n} is pinned by {premise}, which the readings of {s.claim} do not rest on"
        unless (← spells α (((Generated.pins.lookup premise).getD "").splitOn " ")) do
          throwError "{n} is pinned by {premise}, which pins no value of {← ppExpr α}"
        pure true
    let witnessed ← mentions s.witnesses t
    let refuse := pure { acc with ignored := acc.ignored.push s!"under {← ppExpr t}, which an ∃ variable can leave empty" }
    let some capped ← if witnessed then threshold s t else pure (some #[]) | refuse
    let related ← if witnessed then pure #[] else relates s t
    if (capped ++ related).any s.capped.contains || capped.any s.bounded.contains then return ← refuse
    withLocalDecl n bi t fun x =>
      scan (b.instantiate1 x) acc { s.enter x with capped := s.capped ++ capped, bounded := s.bounded ++ related,
                                                   pinned := if pinned then s.pinned.push x else s.pinned }
  | .letE _ _ v b _ => do scan (← Core.betaReduce (b.instantiate1 v)) acc s
  | e =>
    if e.isAppOfArity ``And 2 then
      let left := e.appFn!.appArg!
      let acc ← scan left acc s
      return ← withLocalDeclD `proved left fun h => scan e.appArg! acc { s with proved := s.proved.push h }
    if e.isAppOfArity ``TensorEngine.Serves.upper 1 || e.isAppOfArity ``TensorEngine.Serves.lower 1 then
      return ← scan e.appArg! acc s
    if e.isAppOfArity ``Exists 2 then
      return ← binder e.appArg! fun x body => do
        scan body acc (if ← isProof x then { s.enter x with proved := s.proved.push x } else s.enter x true)
    if e.isAppOfArity `Filter.Eventually 3 && e.appArg!.getAppFn.isConstOf `Filter.atTop then
      if ← mentions s.witnesses e.appArg! then
        return { acc with ignored := acc.ignored.push s!"eventually in {← ppExpr e.appArg!}, which an ∃ variable can empty" }
      return ← binder (e.getArg! 1) fun x body => do
        unless ← directed (← inferType x) do
          return { acc with ignored := acc.ignored.push s!"eventually in {← ppExpr (← inferType x)}, maybe not directed or unbounded" }
        scan body acc { s.enter x with capped := s.capped.push x }
    let (a, b, equal) ← match order? e with
      | some (lo, hi, _) => pure (lo, hi, false)
      | none => if e.isAppOfArity ``Eq 3 then pure (e.getArg! 1, e.getArg! 2, true) else return acc
    let mut acc := acc
    if let some q := marked? a then acc ← read s acc q b true equal
    if let some q := marked? b then acc ← read s acc q a false equal
    return acc

/-- Whether factor `hi` of an upper bound and `lo` of a lower one (closures over one context) are of the same order:
    equal, or a sum and the maximum of its terms (between them, neither term is negative, so the sum is at most twice
    the maximum). -/
def sameOrder (hi lo : Expr) : MetaM Bool := do
  if ← isDefEq hi lo then return true
  lambdaTelescope lo fun xs lo => do
    let hi := (hi.beta xs).consumeMData
    let lo := lo.consumeMData
    if lo.isAppOfArity ``Max.max 4 && hi.isAppOfArity ``HAdd.hAdd 6 then
      return (← isDefEq (lo.getArg! 2) (hi.getArg! 4)) && (← isDefEq (lo.getArg! 3) (hi.getArg! 5))
    return false

/-- Whether bounds `u` (above) and `l` (below) fix a scale, on the same quantity, in the same context, of the same
    order. -/
def pairs (u l : Bound) : MetaM Bool := do
  let same (xs ys : Array Expr) : MetaM Bool := do
    if xs.size != ys.size then return false
    let mut rest := ys
    for x in xs do
      let some i ← rest.findIdxM? (sameOrder x) | return false
      rest := rest.eraseIdx! i
    return true
  return u.fixes && l.fixes && (← isDefEq u.q l.q) && (← same u.num l.num) && (← same u.den l.den)

/-- The side a marked statement concludes (`none`: it pins none). -/
def sideOfFound (f : Found) : MetaM (Option Side) := do
  if f.exact || (← f.upper.anyM fun u => f.lower.anyM (pairs u)) then return some .exact
  if !f.upper.isEmpty then return some .upper
  if f.lower.any (·.positive) then return some .lower
  return none

/-- The side `statement` (`<claim>_identity` or `<claim>_lower`) concludes: its marked form's (`<statement>_sides`,
    which must unfold to it), upper without one; with what the scan found and why the form is rejected, if it is. -/
def derivedSide (statement : Name) : MetaM (Option Side × Found × Option String) := do
  let sides := statement.appendAfter "_sides"
  let env ← getEnv
  let some info := env.find? sides | return (some .upper, {}, none)
  let some original := env.find? statement | return (none, {}, some s!"no declaration {statement}")
  let some value := info.value? | return (none, {}, some s!"{sides} is no definition")
  if info.levelParams.length != original.levelParams.length then
    return (none, {}, some s!"{sides} and {statement} differ in universe parameters")
  let levels := info.levelParams.map Level.param
  unless ← isDefEq (mkConst sides levels) (mkConst statement levels) do
    return (none, {}, some s!"{sides} does not unfold to {statement}")
  let last := match statement with
    | .str _ last => last
    | _ => ""
  let claim := (last.dropEnd (if last.endsWith "_lower" then 6 else 9)).toString
  try
    let found ← scan value {} { claim }
    return (← sideOfFound found, found, none)
  catch e => return (none, {}, some (← e.toMessageData.toString))

def sideLabel : Option Side → String
  | some s => sideName s
  | none => "none"

elab "#check_credits" : command => do
  for c in Generated.credits do
    for (thm, statement) in c.theorems do
      if let some why ← fault thm.toName statement.toName then
        throwError "credit table, {c.claim}: {why}"
    let some (_, statement) := c.theorems.head? | throwError "credit table, {c.claim}: no theorem"
    let (side, found, rejected) ← liftTermElabM (derivedSide statement.toName)
    if let some why := rejected then throwError "credit table, {c.claim}: {why}"
    -- a claim's own lower bound (`Claim.lower`) is credited lower whenever its statement pins at least that side
    let lowerRow := statement.endsWith "_lower" && c.side == .lower && side == some .exact
    unless side == some c.side || lowerRow do
      throwError "credit table, {c.claim}: credited {sideName c.side}, its marked statement concludes {sideLabel side}{
        if found.ignored.isEmpty then "" else s!" (ignored: {found.ignored.toList})"}"

/-- `#print_sides`: each marked statement's side, as `side <statement> <side>` lines (read by `tools/claim_kinds.py`), a
    rejected one's reason as an error. -/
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
    if let some why := rejected then
      logError m!"{statement}: {why}"
      continue
    IO.println s!"side {statement} {sideLabel side} {found.ignored.toList}"

end TensorEngine.Core.CreditCheck
