/- The verified core's scales with LP unknowns: `exponents.Affine`, a scale (`Core/Scale.lean`: a `Mono` or an
   `Envelope`) plus a rational combination of unknown exponents; a `Mono` or an `Envelope` is one with no unknown.
   The instance of the rules' scale algebra (`Rules/Generic/Algebra.lean`) the generic evaluator is meant to run the
   shipped rules on (nothing calls it yet: todo R10 step 8, stage 3). Orders and the max / min are taken only between
   scales with the same unknowns, where they are exact whatever the unknowns are. A max or min drops an operand the
   other dominates and is otherwise not reduced (`exponents.normal` reduces fully), so `isMono` and `isOne`, which
   read the form, can answer `false` on a scale equal to a monomial on every ray. `saturate` is the min, not the
   solver context's. Per-operation soundness: `Proofs/Core/Affine.lean`. Lean core only. -/
import TensorEngine.Core.Scale
import TensorEngine.Rules.Generic.Algebra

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
