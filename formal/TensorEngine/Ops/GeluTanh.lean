/- Executable tanh-approximated GELU (`torch_ops.act(x, 'gelu_tanh')` = `F.gelu(approximate='tanh')`), in the
   conventions of `TensorEngine/Ops.lean`. Bridged to ℝ in `TensorEngine/OpsReal/GeluTanh.lean`; evaluated on Float by
   `PrimCheck/Elementwise.lean` and compared with torch (forward only) by `tests/test_lean_differential_elementwise.py`.

   `geluTanh` = x/2 (1 + tanh(β (x + κ x³))), ATen's `0.5 x (1 + tanh(kBeta (x + kKappa x³)))`; β = kBeta = √(2/π)
   is written as the decimal expansion of the float64 (Float has no π). -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- ATen's `kBeta` = √(2/π), as the decimal expansion of the float64. -/
def geluTanhBeta [Div α] [Scalar α] : α := Scalar.ofNat 7978845608028654 / Scalar.ofNat 10000000000000000

/-- ATen's `kKappa` = 0.044715. -/
def geluTanhKappa [Div α] [Scalar α] : α := Scalar.ofNat 44715 / Scalar.ofNat 1000000

/-- `F.gelu(approximate='tanh')`: x/2 (1 + tanh(β (x + κ x³))). -/
def geluTanh [One α] [Add α] [Mul α] [Div α] [Scalar α] (x : α) : α :=
  x / Scalar.ofNat 2 * (1 + Scalar.tanh (geluTanhBeta * (x + geluTanhKappa * (x * x * x))))

end TensorEngine.Ops
