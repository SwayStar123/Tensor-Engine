/- Executable backward maps of abs and exp (`torch_ops.act`'s autograd): `absVjp` = dy sgn(x), torch's sgn 0 = 0;
   `expVjp` = dy exp(x). Kept apart from `Ops/Elementwise.lean` so the claims and checks reading them rebuild only
   their own importers. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- Backward of `torch.abs` (torch: `sgn(x) * dy`): dy where x > 0, -dy where x < 0, 0 at 0. -/
def absVjp [Zero α] [Neg α] [LT α] [DecidableRel (α := α) (· < ·)] (dy x : α) : α :=
  if 0 < x then dy else if x < 0 then -dy else 0

/-- Backward of `torch.exp`: dy exp(x). -/
def expVjp [Mul α] [Scalar α] (dy x : α) : α := dy * Scalar.exp x

end TensorEngine.Ops
