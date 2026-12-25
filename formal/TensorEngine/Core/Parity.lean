/- Parity in var of a program's slots, every parameter fixed: zero, odd, even or unknown, by structural rules (var
   odd, a zero constant zero, others even; odd functions and negation keep a parity, any function keeps evenness; sums
   and products by the parity rules). Soundness: `Proofs/Core/Parity.lean` (`parity_sound`). Also the certificate's
   `odd` table over a scalar term (`Core/ScalarParity.lean`). Lean core only. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval

/-- A slot's parity in var; `zero` (identically zero) is both odd and even. -/
inductive Parity
  | zero
  | odd
  | even
  | unknown
  deriving DecidableEq

namespace Parity

/-- Even in var: zero or even. -/
def isEven : Parity → Bool
  | zero | even => true
  | _ => false

/-- Of a sum or difference: a zero term keeps the other's. -/
def add : Parity → Parity → Parity
  | zero, p | p, zero => p
  | odd, odd => odd
  | even, even => even
  | _, _ => unknown

/-- Of a product. -/
def mul : Parity → Parity → Parity
  | unknown, _ | _, unknown => unknown
  | zero, _ | _, zero => zero
  | odd, odd | even, even => even
  | odd, even | even, odd => odd

/-- Of a function that is not odd: even stays even. -/
def apply : Parity → Parity
  | zero | even => even
  | _ => unknown

/-- Of any function of several operands: even where every operand is. -/
def map (ps : List Parity) : Parity := if ps.all isEven then even else unknown

end Parity

/-- Parity alone cannot certify the domain of log1p. -/
def parityOps : Ops Parity where
  rat q := if q == 0 then .zero else .even
  pi := .even
  param _ := .even
  var := .odd
  add := Parity.add
  sub := Parity.add
  mul := Parity.mul
  neg a := a
  sq a := a.mul a
  inv a := some a
  sqrt a := some a.apply
  exp := Parity.apply
  log1p _ := none
  tanh a := a
  erf a := a
  sin a := some a
  softplus a := some a.apply
  atan a := some a
  abs a := some (a.mul a)
  sign a := some a

end TensorEngine.Core.Interval
