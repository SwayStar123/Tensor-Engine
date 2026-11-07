/- Executable maps of the activations whose forward or backward `Ops/Elementwise.lean` does not hold
   (`torch_ops.act` and its autograd, in ATen's operation order): `absAct`, the leaky ReLU family `leakyRelu s`
   (slope s), `sqrtAct`, and the backward maps of abs, exp, leaky ReLU and sqrt. Kept apart from
   `Ops/Elementwise.lean` so the claims and checks reading them rebuild only their own importers. -/
import TensorEngine.Ops.Elementwise

namespace TensorEngine.Ops

variable {α : Type}

/-- `torch.abs`: -x where x < 0, else x. -/
def absAct [Zero α] [Neg α] [LT α] [DecidableRel (α := α) (· < ·)] (x : α) : α :=
  if x < 0 then -x else x

/-- Backward of `torch.abs` (torch: `sgn(x) * dy`): dy where x > 0, -dy where x < 0, 0 at 0. -/
def absVjp [Zero α] [Neg α] [LT α] [DecidableRel (α := α) (· < ·)] (dy x : α) : α :=
  if 0 < x then dy else if x < 0 then -dy else 0

/-- Backward of `torch.exp`: dy exp(x). -/
def expVjp [Mul α] [Scalar α] (dy x : α) : α := dy * Scalar.exp x

/-- `F.leaky_relu(x, s)` (ATen: x > 0 ? x : x s). -/
def leakyRelu [Zero α] [Mul α] [LT α] [DecidableRel (α := α) (· < ·)] (s x : α) : α :=
  if 0 < x then x else x * s

/-- Backward of `leaky_relu` (ATen's `leaky_relu_backward`): x > 0 ? dy : dy s. -/
def leakyReluVjp [Zero α] [Mul α] [LT α] [DecidableRel (α := α) (· < ·)] (s dy x : α) : α :=
  if 0 < x then dy else dy * s

/-- `torch.sqrt`. -/
def sqrtAct [Scalar α] (x : α) : α := Scalar.sqrt x

/-- Backward of `torch.sqrt` (ATen: dy / (2 result)). -/
def sqrtVjp [Mul α] [Div α] [Scalar α] (dy x : α) : α := dy / (Scalar.ofNat 2 * Scalar.sqrt x)

end TensorEngine.Ops
