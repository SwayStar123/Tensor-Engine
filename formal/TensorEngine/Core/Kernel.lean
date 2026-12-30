/- The activation registry's entries the valued term (`TermEval`) and NETSOR programs evaluate, keyed by registry name:
   each map (`apply`, `Ops`' executed op) and its slope (`slope`, its executed VJP at dy = 1). An entry belongs here only
   with the class's proof in `Proofs/Core/Kernel.lean` (continuous, |f x| ≤ 1 + |x|, differentiable with derivative
   `slope` off a kink at 0, |slope| ≤ 2, slope 1 ≠ 0), which every limit and pass proof reads instead of the entry. -/
import TensorEngine.Ops.Elementwise
import TensorEngine.Ops.Gelu
import TensorEngine.Ops.GeluTanh

namespace TensorEngine.Core

open TensorEngine.Ops

namespace Term

/-- Scalar operations of the valued term and its pullback. -/
class Num (α : Type) extends Zero α, One α, Add α, Sub α, Mul α, Neg α, Div α, Max α, Min α, LT α,
    Scalar α, ScalarErf α where
  decLt : DecidableRel (α := α) (· < ·)

instance : Num Float := { decLt := fun a b => inferInstanceAs (Decidable (a < b)) }

instance {α : Type} [Num α] : DecidableRel (α := α) (· < ·) := Num.decLt

end Term

namespace Netsor

inductive Kernel
  | relu | tanh | silu | gelu | geluTanh | sigmoid | sin | cos | abs
deriving BEq, DecidableEq, Repr

def Kernel.ofName : String → Option Kernel
  | "relu" => some .relu
  | "tanh" => some .tanh
  | "silu" => some .silu
  | "gelu" => some .gelu
  | "gelu_tanh" => some .geluTanh
  | "sigmoid" => some .sigmoid
  | "sin" => some .sin
  | "cos" => some .cos
  | "abs" => some .abs
  | _ => none

/-- The slope jumps at 0: a VJP there needs the no-atom check. -/
def Kernel.kink : Kernel → Bool
  | .relu | .abs => true
  | _ => false

variable {α : Type} [Term.Num α]

def Kernel.apply : Kernel → α → α
  | .relu => Ops.relu
  | .tanh => Ops.tanhAct
  | .silu => Ops.silu
  | .gelu => Ops.gelu
  | .geluTanh => Ops.geluTanh
  | .sigmoid => Ops.sigmoid
  | .sin => Scalar.sin
  | .cos => Scalar.cos
  | .abs => fun x => if x < 0 then -x else x

def Kernel.slope : Kernel → α → α
  | .relu => reluVjp 1
  | .tanh => tanhVjp 1
  | .silu => siluVjp 1
  | .gelu => geluVjp 1
  | .geluTanh => geluTanhVjp 1
  | .sigmoid => sigmoidVjp 1
  | .sin => Scalar.cos
  | .cos => fun x => -Scalar.sin x
  | .abs => fun x => if x < 0 then -1 else if 0 < x then 1 else 0

end Netsor
end TensorEngine.Core
