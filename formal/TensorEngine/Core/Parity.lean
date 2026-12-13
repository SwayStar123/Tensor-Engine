/- Parity in var of a program's slots, every parameter fixed: odd, even or unknown, by structural rules (var odd,
   constants even; odd functions and negation keep a parity, any function keeps evenness; sums and products by the
   parity rules). Soundness: `Proofs/Core/Parity.lean` (`parity_sound`). Lean core only. -/
import TensorEngine.Core.Program

namespace TensorEngine.Core.Interval

/-- A slot's parity in var. -/
inductive Parity
  | odd
  | even
  | unknown
  deriving DecidableEq

namespace Parity

/-- Of a sum or difference. -/
def add : Parity → Parity → Parity
  | odd, odd => odd
  | even, even => even
  | _, _ => unknown

/-- Of a product. -/
def mul : Parity → Parity → Parity
  | odd, odd | even, even => even
  | odd, even | even, odd => odd
  | _, _ => unknown

/-- Of a function that is not odd: even stays even. -/
def apply : Parity → Parity
  | even => even
  | _ => unknown

end Parity

/-- The parity algebra: total, so every program runs. -/
def parityOps : Ops Parity where
  rat _ := .even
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
  log1p a := some a.apply
  tanh a := a
  erf a := a
  sin a := some a
  softplus a := some a.apply
  abs a := some (a.mul a)
  sign a := some a

end TensorEngine.Core.Interval
