/- `#check_credits`: every entry of the credit table (`Generated/Credit.lean`) names theorems that exist, each stating
   exactly its claim's generated statement and using only `propext`, `Classical.choice` and `Quot.sound`; and its side
   is the side the statement's marked form (`Generated/Sides/`, which must unfold to the statement) concludes (`scan`):
   exact for a marked quantity equal to a posynomial of inputs, or bounded above and below in the same context by
   bounds of the same order (equal bar positive constants, none an `∃` variable that may depend on a scale); else upper
   for one bounded above, lower for one bounded below by a strictly positive form. Nothing counts under a premise an
   `∃` variable can make unsatisfiable. A credited marked statement that pins no side fails. Run by the package root
   (`TensorEngine.lean`), which imports every claim's proofs and marked forms. -/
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

/-- Where `scan` is: the binders and assumptions it entered (`ctx`, which two bounds must share to pair), the variables
    of the `∃`s among them (`witnesses`), the proved conjuncts it assumed (`proved`), the variables a premise bounds by
    a witness (`capped`) and those an order or equality premise bounds otherwise (`bounded`). -/
structure Scope where
  ctx : Array Expr := #[]
  witnesses : Array Expr := #[]
  proved : Array Expr := #[]
  capped : Array Expr := #[]
  bounded : Array Expr := #[]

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

/-- Heads summing their last argument, a function: an atom when its body is a magnitude. -/
def sumHeads : List Name := [`Finset.sum, `MeasureTheory.integral]

/-- Types whose values are nonnegative. -/
def nonnegativeTypes : List Name := [`NNReal, `ENNReal]

/-- Types whose division and inverse keep a positive value positive. -/
def fieldTypes : List Name := [`Real, `NNReal]

/-- How many hypotheses `a ≤ e` a sign chain follows (`0 < B`, `B ≤ D`: `D` is positive). -/
def chainDepth : Nat := 3

/-- An input: a variable or an applied variable. -/
def isInput (e : Expr) : Bool := e.getAppFn.consumeMData.isFVar

/-- A monomial of inputs of any sign: inputs, positive numerals, and negations, inverses, casts, cardinalities, products,
    quotients and numeral powers of those (no sum: a sum of signed terms can cancel). -/
partial def isInputMonomial (e : Expr) : MetaM Bool := do
  let e := e.consumeMData.headBeta
  if isInput e || (numeral? e).any (· > 0) then return true
  let some head := e.getAppFn.constName? | return false
  let args := e.getAppArgs
  match head, args.size with
  | ``HMul.hMul, 6 | ``HDiv.hDiv, 6 => return (← isInputMonomial args[4]!) && (← isInputMonomial args[5]!)
  | ``Neg.neg, 3 | ``Inv.inv, 3 | ``Nat.cast, 3 => isInputMonomial args[2]!
  | `NNReal.toReal, 1 | `Finset.card, 2 => isInputMonomial args.back!
  | ``HPow.hPow, 6 => return (numeral? args[5]!).isSome && (← isInputMonomial args[4]!)
  | _, _ => return false

/-- Whether `e` sums over a `Finset` that reduces to `∅` (zero, as the numeral `0` is no form). -/
def emptySum (e : Expr) : MetaM Bool := do
  unless e.isAppOfArity `Finset.sum 5 do return false
  let domain := e.getArg! 3
  try isDefEq domain (← mkAppOptM ``EmptyCollection.emptyCollection #[← inferType domain, none])
  catch _ => return false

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
  if atomHeads.contains head then
    return form == .magnitude || (← args.allM fun a => do
      return (← isStructural a) || (← isInputMonomial a) || (← recur .posynomial a))
  if sumHeads.contains head && args.size > 0 then
    if form != .magnitude && (← emptySum e) then return false
    return ← lambdaTelescope args.back! fun _ body => recur (if form == .magnitude then .magnitude else .posynomial) body
  match head, args.size with
  | ``HAdd.hAdd, 6 => return form != .monomial && (← recur form args[4]!) && (← recur form args[5]!)
  | ``HMul.hMul, 6 => return (← recur form args[4]!) && (← recur form args[5]!)
  | ``HDiv.hDiv, 6 => return (← recur form args[4]!) && (← recur inner args[5]!)
  | ``Inv.inv, 3 => recur inner args[2]!
  | ``HPow.hPow, 6 =>
    match numeral? args[5]! with
    | some k =>
      if k % 2 == 0 && k > 0 then return form == .magnitude || (← isInputMonomial args[4]!) || (← recur form args[4]!)
      else recur form args[4]!
    | none => recur inner args[4]!
  | ``Max.max, 4 => return form != .monomial && (← recur form args[2]!) && (← recur form args[3]!)
  | ``ite, 5 => return form == .magnitude && (← recur form args[3]!) && (← recur form args[4]!)
  | ``Min.min, 4 => return form == .magnitude && (← recur form args[2]!) && (← recur form args[3]!)
  | `Finset.prod, 5 => lambdaTelescope args[4]! fun _ body => recur (if form == .magnitude then .magnitude else .monomial) body
  | _, _ => return false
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
    constants (numerators, denominators); a lower one counts alone only when strictly `positive`, and one pairs only
    when its factors mention no `∃` variable (`free`: a witness may track the quantity). -/
structure Bound where
  q : Expr
  num : Array Expr
  den : Array Expr
  positive : Bool := true
  free : Bool

/-- What a marked statement concludes about its marked quantities. -/
structure Found where
  upper : Array Bound := #[]
  lower : Array Bound := #[]
  exact : Bool := false
  ignored : Array String := #[]       -- marked conclusions that pin no side, and why

/-- The two sides of an order or equality, both ways round. -/
def sides (c : Expr) : Array (Expr × Expr) :=
  match order? c with
  | some (lo, hi, _) => #[(lo, hi), (hi, lo)]
  | none => if c.isAppOfArity ``Eq 3 then #[(c.getArg! 1, c.getArg! 2), (c.getArg! 2, c.getArg! 1)] else #[]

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

/-- The factors of `b` that are not positive constants (numerators, denominators), for a bound on `q`: a constant is
    positive and mentions only `∃` variables and variables bound before every variable of `q` and of their types (the
    parameters the bound's constants may depend on), and none of its `∃` variables is bound after a variable of `q`, or
    one an order or equality premise relates it to, that is not a function (a scale: such a witness may absorb it; a
    function is a configuration). -/
def orderFactors (s : Scope) (q b : Expr) : MetaM (Array Expr × Array Expr) := do
  let mut premises := #[]
  for d in ← getLCtx do
    if !d.isImplementationDetail && (← isProp d.type) then premises := premises ++ conjuncts (← instantiateMVars d.type)
  -- the variables of `q` and of their types (`aliases`: and those an order or equality premise relates them to)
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
          if aliases then
            todo := todo ++ premises.flatMap fun c => (sides c).filterMap fun (a, b) => if a.consumeMData == x then b else none
    return vars
  let vars ← close false
  let first := (vars.filterMap s.ctx.idxOf?).foldl min s.ctx.size
  let parameters := s.witnesses ++ s.ctx.extract 0 first
  let constant (x : Expr) : MetaM Bool := do
    return !(← instantiateMVars x).hasAnyFVar (fun v => !parameters.contains (.fvar v)) && (← positive s chainDepth x)
  let (num, den) := factors b
  let index (x : Expr) := (s.ctx.idxOf? x).getD s.ctx.size
  let scales ← (← close true).filterM fun v => do return !(← whnf (← inferType v)).isForall
  let tied (x : Expr) : MetaM Bool := s.witnesses.anyM fun w => do
    return scales.any (index · < index w) && (← mentions #[w] x)
  let keep (x : Expr) : MetaM Bool := return !(← constant x) || (← tied x)
  return (← num.filterM keep, ← den.filterM keep)

/-- `b` as a `Bound` on `q` (`orderFactors`). -/
def bound (s : Scope) (q b : Expr) (positive := true) : MetaM Bound := do
  let (num, den) ← orderFactors s q b
  return { q := ← mkLambdaFVars s.ctx q, num := ← num.mapM (mkLambdaFVars s.ctx),
           den := ← den.mapM (mkLambdaFVars s.ctx), positive, free := !(← (num ++ den).anyM (mentions s.witnesses)) }

/-- `acc` with the conclusion that the marked `q` is at most `other` (`upper`), at least it, or equal to it (`equal`:
    exact when the factors of `other` bar positive constants are free of `∃` variables and each a posynomial or a
    monomial of inputs: a product fixes the scale whatever its factors' signs, a sum only without cancellation). Ignored
    when `other` mentions `q`, or when `q` mentions an `∃` variable (a witness bounds neither the quantity at the
    engine's configuration nor, from above, its supremum). -/
def read (s : Scope) (acc : Found) (q other : Expr) (upper equal : Bool) : MetaM Found := do
  let skip (why : String) := pure { acc with ignored := acc.ignored.push why }
  if (← instantiateMVars other).find? (· == q) |>.isSome then return ← skip "bounded by itself"
  if ← mentions s.witnesses q then return ← skip "about an ∃-bound variable"
  if upper || equal then
    let acc := { acc with upper := acc.upper.push (← bound s q other) }
    if !equal then return acc
    let (num, den) ← orderFactors s q other
    if ← (num ++ den).allM fun x => do
        return !(← mentions s.witnesses x) && ((← isInputMonomial x) || (← isForm s .posynomial x)) then
      return { acc with exact := true }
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

/-- The variables premise `t` bounds by an `∃` variable `w` (`none`: it bounds something else), when no choice of `w`
    leaves it unsatisfiable alone: `w ≤ e` for `e` free of `∃` variables in a type without maximum (whether `e` is
    unbounded is the statement's own claim: reviewed, not checked), or `v ≤ w` for a variable `v` and a positive `w`;
    under an `ite` on a condition free of `∃` variables. -/
partial def threshold (s : Scope) (t : Expr) : MetaM (Option (Array Expr)) := do
  let t := t.consumeMData
  if t.isAppOfArity ``ite 5 then
    if ← mentions s.witnesses (t.getArg! 1) then return none
    let (some a, some b) := (← threshold s (t.getArg! 3), ← threshold s (t.getArg! 4)) | return none
    return some (a ++ b)
  let some (lo, hi, _) := order? t | return none
  let (lo, hi) := (lo.consumeMData, hi.consumeMData)
  let witness (x : Expr) := s.witnesses.contains x
  let some j := s.ctx.idxOf? lo | return none
  if witness lo then
    let later ← (s.ctx.extract (j + 1) s.ctx.size).filterM (mentions #[·] hi)
    let unbounded ← try pure (← synthInstance? (← mkAppOptM `NoMaxOrder #[← inferType hi, none])).isSome catch _ => pure false
    return if !(← mentions s.witnesses hi) && !later.isEmpty && unbounded then some later else none
  let some i := s.ctx.idxOf? hi | return none
  return if witness hi && i < j && (← positive s chainDepth hi) then some #[lo] else none

/-- The variables an order or equality premise `t` bounds, bar from below by zero. -/
def bareBounds (s : Scope) (t : Expr) : Array Expr :=
  (conjuncts t).foldl (init := #[]) fun acc c =>
    let lower := (order? c).any fun (lo, _, _) => numeral? lo == some 0
    acc ++ if lower then #[] else ((sides c).map (·.1.consumeMData)).filter s.ctx.contains

/-- The marked conclusions of `e`, past its binders, hypotheses, `∃`s, lets (substituted) and `∀ᶠ _ in atTop`, and
    through `∧` (whose left conjunct is a hypothesis for the right one: both are proved) and side markers (`Serves`).
    Nothing under a binder whose type mentions an `∃` variable counts, unless it is a `threshold` on variables no other
    order or equality premise bounds: the witness could empty it. -/
partial def scan (e : Expr) (acc : Found) (s : Scope := {}) : MetaM Found := do
  match e.consumeMData.headBeta with
  | .forallE n t b bi => do
    let witnessed ← mentions s.witnesses t
    let refuse := pure { acc with ignored := acc.ignored.push s!"under {← ppExpr t}, which an ∃ variable can leave empty" }
    let some capped ← if witnessed then threshold s t else pure (some #[]) | refuse
    let bare := if witnessed then #[] else bareBounds s t
    if (capped ++ bare).any s.capped.contains || capped.any s.bounded.contains then return ← refuse
    withLocalDecl n bi t fun x =>
      scan (b.instantiate1 x) acc { s.enter x with capped := s.capped ++ capped, bounded := s.bounded ++ bare }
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
      return ← binder (e.getArg! 1) fun x body => scan body acc (s.enter x)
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

/-- Whether bounds `u` (above) and `l` (below) are `free`, on the same quantity, in the same context, of the same
    order. -/
def pairs (u l : Bound) : MetaM Bool := do
  let same (xs ys : Array Expr) : MetaM Bool := do
    if xs.size != ys.size then return false
    let mut rest := ys
    for x in xs do
      let some i ← rest.findIdxM? (sameOrder x) | return false
      rest := rest.eraseIdx! i
    return true
  return u.free && l.free && (← isDefEq u.q l.q) && (← same u.num l.num) && (← same u.den l.den)

/-- The side a marked statement concludes (`none`: it pins none). -/
def sideOfFound (f : Found) : MetaM (Option Side) := do
  if f.exact || (← f.upper.anyM fun u => f.lower.anyM (pairs u)) then return some .exact
  if !f.upper.isEmpty then return some .upper
  if f.lower.any (·.positive) then return some .lower
  return none

/-- The side `statement` concludes: its marked form's (`<statement>_sides`, which must unfold to it), upper without
    one; with what the scan found and why the form is rejected, if it is. -/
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
  let found ← scan value {}
  return (← sideOfFound found, found, none)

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
    IO.println s!"side {statement} {sideLabel side} {found.ignored.toList}"

end TensorEngine.Core.CreditCheck
