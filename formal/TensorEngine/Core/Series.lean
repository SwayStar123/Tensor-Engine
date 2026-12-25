/- Interval polynomials on the unit cell. All coefficients (including the remainder)
   may vary pointwise; integration needs no derivative hypotheses. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval.Nest

abbrev Series := List Ival

namespace Series

def unit : Ival := ⟨0, Ival.pow2 P⟩

def eval (X : Ival) : Series → Ival
  | [] => .zero
  | c :: p => c.add (X.mul (eval X p))

def plus : Series → Series → Series
  | [], q => q
  | p, [] => p
  | a :: p, b :: q => a.add b :: plus p q

def scale (a : Ival) (p : Series) : Series := p.map (a.mul ·)

def mul : Series → Series → Series
  | [], _ => []
  | a :: p, q => plus (scale a q) (if p.isEmpty then [] else .zero :: mul p q)

/-- Collapse the high-order tail into the last interval coefficient. -/
def cut : Nat → Series → Series
  | _, [] => []
  | 0, p => [eval unit p]
  | n + 1, a :: p => a :: cut n p

def degree := 10

def order := 11

def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

def error : Ival :=
  let u := Ival.cdiv (2 * Ival.pow2 P) (fact order)
  ⟨-u, u⟩

/-- Horner in x·p(x), keeping only degree + 1 coefficients. -/
def horner (p : Series) : Series → Series
  | [] => []
  | a :: as => a :: cut (degree - 1) (mul p (horner p as))

def coeffs (i : Nat) : Nat → Series
  | 0 => [error]
  | n + 1 => Ival.one.divNat (fact i) :: coeffs (i + 1) n

def exp : Series → Series
  | [] => [.one]
  | a :: p =>
    let R := unit.mul (eval unit p)
    if p.isEmpty then [a.exp]
    else if R.mag ≤ Ival.pow2 P then
      scale a.exp (horner p (coeffs 0 order))
    else [(a.add R).exp]

/-- Enclose the unit-cell integral of a series times x ^ i. -/
def integral (i : Nat) : Series → Ival
  | [] => .zero
  | a :: p => (a.divNat (i + 1)).add (integral (i + 1) p)

/-- Moments of P weighted by z ^ i / i!, with the exponential remainder in the final coefficient. -/
def moments (z : Series) (i : Nat) (p : Series) : Nat → Series
  | 0 => [integral 0 (scale error p)]
  | n + 1 => (integral 0 p).divNat (fact i) :: moments z (i + 1) (cut degree (mul z p)) n

end Series

/-- A series in the normalized inner coordinate plus an exact multiple of the translation. -/
structure Moving where
  p : Series
  slope : Int := 0

namespace Moving

def fixed (p : Series) : Option Moving := some { p }

def add (a b : Moving) : Moving := ⟨Series.plus a.p b.p, a.slope + b.slope⟩

def neg (a : Moving) : Moving := ⟨a.p.map Ival.neg, -a.slope⟩

def stationary (a : Moving) : Option Series :=
  if a.slope = 0 then some a.p else none

def product (a b : Option Moving) : Option Moving := do
  let A ← (← a).stationary
  let B ← (← b).stationary
  fixed (Series.cut Series.degree (Series.mul A B))

end Moving

open Moving

/-- x = Z - δ and parameter zero = m + δ; nonlinear steps require cancellation of δ. -/
def movingOps (Z : Series) (M : Ival) (box : List Ival) : Ops (Option Moving) where
  rat q := fixed [Ival.ofRat q q]
  pi := fixed [Ival.pi]
  param
    | 0 => some ⟨[M], 1⟩
    | n + 1 => fixed [nth .zero box n]
  var := some ⟨Z, -1⟩
  add a b := a.bind fun x => b.map x.add
  sub a b := a.bind fun x => b.map fun y => x.add y.neg
  neg a := a.map Moving.neg
  mul := product
  sq a := product a a
  exp a := a.bind fun x => x.stationary.bind fun p => fixed (Series.exp p)
  tanh _ := none
  erf _ := none
  inv _ := none
  sqrt _ := none
  log1p _ := none
  sin _ := none
  softplus _ := none
  atan _ := none
  abs _ := none
  sign _ := none

end TensorEngine.Core.Interval.Nest
