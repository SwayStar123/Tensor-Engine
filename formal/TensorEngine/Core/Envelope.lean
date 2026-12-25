/- Signed affine and exponential majorants in two variables. Eliminating a standard Gaussian
   adds half the square of its coefficient to the intercept. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval.Nest

structure Plane where
  c : Rat
  v : Rat := 0
  z : Rat := 0
  deriving DecidableEq

namespace Plane

def plus (a b : Plane) : Plane := ⟨a.c + b.c, a.v + b.v, a.z + b.z⟩

def scale (q : Rat) (a : Plane) : Plane := ⟨q * a.c, q * a.v, q * a.z⟩

def avg (a : Plane) : Plane := { c := a.c + a.z ^ 2 / 2, v := a.v }

def zero : Plane := { c := 0 }

end Plane

/-- The slot is ≥ lo, ≤ hi, bounded in magnitude by exp(cap), equal to num,
    in [0, 1] (unit) or in [−1, 0] (negUnit) when the corresponding field is set. -/
structure Bound where
  lo : Option Plane := none
  hi : Option Plane := none
  cap : Option Plane := none
  num : Option Rat := none
  unit : Bool := false
  negUnit : Bool := false

namespace Bound

def point (q : Rat) : Bound :=
  { lo := some { c := q }, hi := some { c := q }, num := some q, unit := decide (q = 1) }

def affine (a : Plane) : Bound := { lo := some a, hi := some a }

def add (a b : Bound) : Bound :=
  { lo := a.lo.bind fun l => b.lo.map l.plus
    hi := a.hi.bind fun u => b.hi.map u.plus }

def neg (a : Bound) : Bound :=
  { lo := a.hi.map (.scale (-1)), hi := a.lo.map (.scale (-1)), cap := a.cap,
    unit := a.negUnit, negUnit := a.unit }

def sub (a b : Bound) : Bound :=
  if a.unit && b.unit then
    { cap := some .zero, unit := decide (a.num = some 1), negUnit := decide (b.num = some 1) }
  else a.add b.neg

def scaledCap (q : Rat) (a : Bound) : Option Plane :=
  a.cap.map fun u => u.plus { c := q.abs - 1 }

def scale (q : Rat) (a : Bound) : Bound :=
  if q ≥ 0 then { lo := a.lo.map (.scale q), hi := a.hi.map (.scale q), cap := a.scaledCap q }
  else { lo := a.hi.map (.scale q), hi := a.lo.map (.scale q), cap := a.scaledCap q }

def mul (a b : Bound) : Bound :=
  match a.num, b.num with
  | some q, _ => b.scale q
  | _, some q => a.scale q
  | _, _ => { cap := a.cap.bind fun u => b.cap.map u.plus }

/-- An upper bound on log t. Keep the intercept small even for very steep slopes. -/
def shift (t : Rat) : Rat := min (t / 2) (t.num.natAbs.log2 + 1 : Nat)

/-- exp(x) ≥ t (x + 1 - shift t) for t ≥ 0. Zero selects the horizontal minorant. -/
def exponential (t : Rat) (a : Bound) : Bound :=
  { lo := if t > 0 then a.lo.map fun l => (l.plus { c := 1 - shift t }).scale t else some .zero
    cap := a.hi
    unit := decide (a.hi = some .zero) }

def avg (a : Bound) : Bound := { cap := a.cap.map Plane.avg, unit := a.unit }

/-- A constant lower bound over the whole (v, z) plane. -/
def constantLower (a : Bound) : Option Rat :=
  if let some c := a.num then some c else if a.unit then some 0 else do
    let l ← a.lo
    guard (l.v = 0 ∧ l.z = 0)
    return l.c

def reciprocal (a : Bound) : Option Bound := do
  let l ← a.constantLower
  guard (0 < l)
  return { cap := some { c := if 1 ≤ l then 0 else shift l⁻¹ } }

def logarithm (a : Bound) : Option Bound := do
  let l ← a.constantLower
  guard (-1 < l)
  return if 0 ≤ l then { lo := some .zero } else {}

end Bound

/-- Select the minorant 0 or x for softplus. Refuse inv and log1p outside certified domains. -/
def bounds (t : Rat) (right : Bool) (ρ : Nat → Bound) (x : Bound) : Ops Bound where
  rat := Bound.point
  pi := { lo := some { c := 3 }, hi := some { c := 4 } }
  param := ρ
  var := x
  add := Bound.add
  sub := Bound.sub
  mul := Bound.mul
  neg := Bound.neg
  sq a := if a.unit then { unit := true, cap := some .zero } else { a.mul a with lo := some .zero }
  inv := Bound.reciprocal
  sqrt a := some { lo := some .zero, cap := a.cap.map (.scale (1 / 2)) }
  exp := Bound.exponential t
  log1p := Bound.logarithm
  tanh _ := { cap := some .zero }
  erf _ := { cap := some .zero }
  sin _ := some { cap := some .zero }
  softplus a := some { lo := if right then a.lo else some .zero }
  abs a := some { lo := some .zero, cap := a.cap }
  atan _ := none
  sign _ := some { cap := some .zero }

def output {α : Type} (o : Ops α) (p : List Instr) (k : Nat) : Option α :=
  (o.run p [] 0).map fun st => o.slot st p.length k

end TensorEngine.Core.Interval.Nest
