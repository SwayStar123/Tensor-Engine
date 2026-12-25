/- The verified core's scales with LP unknowns: `exponents.Affine`, a scale (`Core/Scale.lean`: a `Mono` or an
   `Envelope`) plus a rational combination of unknown exponents; a `Mono` or an `Envelope` is one with no unknown.
   The instance of the rules' scale algebra (`Rules/Generic/Algebra.lean`) the generic evaluator runs the shipped rules
   on. Orders and the max / min are taken only between scales with the same unknowns, where they are exact whatever
   the unknowns are. A max or min drops an operand the other dominates and is otherwise not reduced
   (`exponents.normal` reduces fully), so `isMono` and `isOne`, which read the form, can answer `false` on a scale
   equal to a monomial on every ray. `ScaleAlg.saturate` is the min; the solver context's is `Aff.saturate`.
   Per-operation soundness: `Proofs/Core/Affine.lean`.

   Second half (DESIGN, not built; nothing calls it): the emitter. `AffM` is the solver context (`solve._LPContext`)
   as a `RuleMonad`: requires, emits, the claims read and the exact minima `saturate` could not decide; `runAff` is one
   rule call, `Aff.row` / `ExactMin.below` / `ExactMin.attained` its rows. Statements: `Proofs/Core/AffineEval.lean`.

   SEAM (the A side of `results/fleet200/core_build/if_ab.md` section 5; `Core/Proposal.lean` builds on these names).
   Declared as given there: `ExactMin`, `AffEffects` (`minimums`, `reads`), `AffBind` (`capped`, `minVar`), `AffM`,
   `runAff`, `Emitted`, `Emitted.inChannels`, `Aff.row`, `ExactMin.below`, `ExactMin.attained`. Deviations:
   1. `Aff` is `Core.Affine` (this file's carrier, cl-r10-generic-eval), not a second structure: its constant is a
      `Core.Scale`, its unknown `i` the key `$i` of `coeffs` (`Aff.var`). Apply `Aff.*` functions prefix
      (`Aff.row axis a`): a `Core.Affine` result does not resolve `.row`.
   2. The evaluator is `Generic.evalG` on `EnvG Aff` and `RExpr` (cl-r10-generic-eval). There is no `EnvOf` and no
      `evalOf`; `instantiate` returns `List (EnvG Aff × RExpr)`.
   3. `Aff.row` is `none` also for a constant that is not one monomial, or a `coeffs` key that is not `$i`.
   4. `AffEffects.reads` holds every claim read (exponent, coefficient or value), in order, with repeats.
   The binder owes: every size of the op (each size `Var` and `Attr`, read by the rule or not) projected onto the
   axis (`EnvG.along`, `Core/AffineGuard.lean`); `minVar` injective, uncapped and fresh (`eval_rows`).
   Lean core only. -/
import TensorEngine.Core.Lp
import TensorEngine.Core.Scale
import TensorEngine.Rules.Generic.Monad

namespace TensorEngine.Core

open TensorEngine.Rules

/-- `const` plus the sum of `coeffs`' coefficient times each named unknown (canonical: `Exp.build`). -/
structure Affine where
  const : Scale
  coeffs : Exp := []

namespace Affine

def wf (a : Affine) : Bool := a.const.wf

def ofScale (s : Scale) : Affine := { const := s }

def ofExp (e : Exp) : Affine := ofScale [[e]]

/-- An unknown exponent (`Affine.var`). -/
def var (name : String) : Affine := { const := [[Exp.one]], coeffs := Exp.normalize [(name, 1)] }

def add (a b : Affine) : Affine := ⟨Scale.add a.const b.const, Exp.add a.coeffs b.coeffs⟩

def sub (a b : Affine) : Affine := ⟨Scale.sub a.const b.const, Exp.sub a.coeffs b.coeffs⟩

def smul (k : Rat) (a : Affine) : Affine := ⟨Scale.smul k a.const, Exp.smul k a.coeffs⟩

/-- The two carry the same unknowns: their difference is a scale. -/
def comparable (a b : Affine) : Bool := a.coeffs == b.coeffs

/-- `f ≤ g` on every ray, certified. -/
def below (f g : Scale) : Bool := Scale.le f g matches .ok true

def joinMax (f g : Scale) : Scale := if below f g then g else if below g f then f else Scale.max f g

def joinMin (f g : Scale) : Scale := if below f g then f else if below g f then g else Scale.min f g

def max (a b : Affine) : Except String Affine :=
  if !a.comparable b then throw "the max of scales that differ by an unknown"
  else if !(a.wf && b.wf) then throw "a malformed scale"
  else pure ⟨joinMax a.const b.const, a.coeffs⟩

def min (a b : Affine) : Except String Affine :=
  if !a.comparable b then throw "the min of scales that differ by an unknown"
  else if !(a.wf && b.wf) then throw "a malformed scale"
  else pure ⟨joinMin a.const b.const, a.coeffs⟩

def le (a b : Affine) : Except String Bool :=
  if a.comparable b then Scale.le a.const b.const else throw "an order of scales that differ by an unknown"

def pruneBelow (a b : Affine) : Except String Bool :=
  if a.comparable b then Scale.le a.const b.const else pure false

def unknown (a : Affine) : Bool := !a.coeffs.isEmpty

def isMono (a : Affine) : Bool :=
  !a.unknown && match a.const with
    | [[_]] => true
    | _ => false

def isOne (a : Affine) : Bool := !a.unknown && a.const == [[Exp.one]]

/-- The exponent along one axis alone. -/
def rate (axis : String) (a : Affine) : Except String Rat :=
  if a.unknown then throw "the rate of a scale carrying an unknown"
  else pure (Scale.atOn [axis] (Exp.normalize [(axis, 1)]) a.const)

instance : ScaleAlg Affine where
  ofExp := ofExp
  add := add
  sub := sub
  smul := smul
  max := max
  min := min
  le := le
  pruneBelow := pruneBelow
  saturate := min
  unknown := unknown
  isMono := isMono
  isOne := isOne
  rate := rate

end Affine

end TensorEngine.Core

namespace TensorEngine.Rules

/-- The Affine carrier under the seam's name. -/
abbrev Aff := Core.Affine

/-- `Rules.Effects` over any scale. -/
structure EffectsOf (S : Type) where
  requires : List (S × S) := []
  emits : List (String × S) := []

/-- An exact minimum the context could not decide: its LP variable and its two pieces. -/
structure ExactMin where
  var : Nat
  left : Aff
  right : Aff

structure AffEffects extends EffectsOf Aff where
  minimums : List ExactMin := []
  /-- The claims the taken branches read. -/
  reads : List String := []

/-- What the binder gives a call: the unknowns the recipe caps at 0, and the variable of its k-th exact minimum. -/
structure AffBind where
  capped : Nat → Bool
  minVar : Nat → Option Nat

abbrev AffM := ReaderT AffBind (StateT AffEffects (Except String))

namespace Aff

/-- The unknown a `coeffs` key names (`$i`, as `Core/CertData.lean`'s `termRow` reads it). -/
def unknownOf (k : String) : Option Nat :=
  match k.toList with
  | '$' :: ds => parseNatChars ds
  | _ => none

/-- The LP's unknown `i`. -/
def var (i : Nat) : Aff := Core.Affine.var ("$" ++ toString i)

/-- The unknowns' part as a form: one entry per key (`none`: a key that is no unknown). -/
def form (a : Aff) : Option Solver.Form :=
  (Exp.sortAxes a.coeffs.axes).mapM fun k => (unknownOf k).map fun i => (i, a.coeffs.get k)

/-- The constant, where it is one monomial. -/
def mono (a : Aff) : Option Exp :=
  match a.const with
  | [[e]] => some e
  | _ => none

/-- `a + sub ≤ 0` along `axis` (`termRow`); `none` off the axis. -/
def row (axis : String) (a : Aff) (sub : Solver.Form := []) : Option Solver.Row := do
  let e ← mono a
  let f ← form a
  if e.all (·.1 == axis) then some ⟨f ++ sub, -(e.get axis)⟩ else none

/-- `a ≤ 0` wherever the capped unknowns are nonpositive: a constant at most 1 on every ray, and nonnegative
    coefficients on capped unknowns only. -/
def nonpos (capped : Nat → Bool) (a : Aff) : Bool :=
  Core.Affine.below a.const [[Exp.one]] && (Exp.sortAxes a.coeffs.axes).all fun k =>
    a.coeffs.get k == 0 || (decide (0 ≤ a.coeffs.get k) && (unknownOf k).any capped)

/-- `_LPContext.saturate`: the exact min where the two carry the same unknowns, `x` where `x ≤ cap` is proved, else
    the exact minimum's own variable, its pieces recorded. -/
def saturate (x cap : Aff) : AffM Aff := do
  let b ← read
  if Core.Affine.comparable x cap then
    match Core.Affine.min x cap with
    | .ok a => return a
    | .error e => throw e
  else if nonpos b.capped (Core.Affine.sub x cap) then return x
  else
    let s ← get
    match b.minVar s.minimums.length with
    | some v =>
      set { s with minimums := s.minimums ++ [⟨v, x, cap⟩] }
      return var v
    | none => throw "an exact minimum with no variable bound to it"

end Aff

/-- A reader's value; one that required or emitted is refused (`ReadM.reader`). -/
def AffM.reader {α : Type} (x : RuleM α) : AffM α :=
  match x.run {} with
  | .ok (a, effects) =>
    if effects.requires.isEmpty && effects.emits.isEmpty then pure a else throw "a reader with effects"
  | .error e => throw e

/-- The solver context: effects appended, claims read logged, stated premises not (`ReadM` logs them). -/
instance : RuleMonad Aff AffM where
  requireLe e bound := modify fun s => { s with requires := s.requires ++ [(e, bound)] }
  emit channel e := modify fun s => { s with emits := s.emits ++ [(channel, e)] }
  reader := AffM.reader
  claimRead c _ := modify fun s => { s with reads := s.reads ++ [c.name] }
  shifted _ _ _ out := pure out
  readUnder _ := pure ()
  used _ x := x
  effect x := x
  requiring x := x
  letValue _ x := x
  letScope x := x
  refHeld _ := pure ()
  gradientOf _ x := x
  saturated := Aff.saturate

/-- One call's Affine run. -/
structure Emitted where
  terms : List Aff
  effects : AffEffects

def runAff (b : AffBind) (x : AffM (List Aff)) : Except String Emitted :=
  ((x.run b).run {}).map fun (ts, eff) => ⟨ts, eff⟩

/-- The terms a call in `channel` gives the variables bounding `channels`: its own, and those it emitted there. -/
def Emitted.inChannels (channels : List String) (channel : String) (o : Emitted) : List Aff :=
  (if channels.contains channel then o.terms else []) ++
    (o.effects.emits.filter fun p => channels.contains p.1).map (·.2)

/-- The minimum's variable below each piece: `M - left ≤ 0`, `M - right ≤ 0`. -/
def ExactMin.below (axis : String) (d : ExactMin) : Option (Solver.Row × Solver.Row) := do
  pure (← Aff.row axis (Core.Affine.sub (Aff.var d.var) d.left),
    ← Aff.row axis (Core.Affine.sub (Aff.var d.var) d.right))

/-- The minimum attained, as alternatives (one must hold): `left - M ≤ 0`, `right - M ≤ 0`. -/
def ExactMin.attained (axis : String) (d : ExactMin) : Option (List Solver.Row) := do
  pure [← Aff.row axis (Core.Affine.sub d.left (Aff.var d.var)),
    ← Aff.row axis (Core.Affine.sub d.right (Aff.var d.var))]

end TensorEngine.Rules
