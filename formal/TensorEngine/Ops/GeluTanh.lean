/- Executable tanh-approximated GELU (`torch_ops.act(x, 'gelu_tanh')` = `F.gelu(approximate='tanh')`), in the
   conventions of `TensorEngine/Ops.lean`. Bridged to ℝ in `TensorEngine/OpsReal/GeluTanh.lean`; evaluated on Float by
   `PrimCheck/Elementwise.lean` and compared with torch by `tests/test_lean_differential_elementwise.py`.

   `geluTanh` = x/2 (1 + tanh(β (x + κ x³))), ATen's `0.5 x (1 + tanh(kBeta (x + kKappa x³)))`; β = kBeta = √(2/π)
   is written as the decimal expansion of the float64 (Float has no π). `geluTanhVjp` is ATen's GeluBackward tanh
   branch: dy (1/2 (1 + t) + 1/2 x (1 - t²) β (1 + 3κ x²)), t = tanh(β (x + κ x³)). -/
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

/-- Backward of `F.gelu(approximate='tanh')` (ATen's GeluBackward, tanh branch, in its operation order). -/
def geluTanhVjp [One α] [Add α] [Sub α] [Mul α] [Div α] [Scalar α] (dy x : α) : α :=
  let xSq := x * x
  let inner := geluTanhBeta * (x + geluTanhKappa * (xSq * x))
  let t := Scalar.tanh inner
  let left := 1 / Scalar.ofNat 2 * x
  let leftDerivative := 1 / Scalar.ofNat 2 * (1 + t)
  let innerDerivative := geluTanhBeta * (1 + Scalar.ofNat 3 * geluTanhKappa * xSq)
  dy * (leftDerivative + left * (1 - t * t) * innerDerivative)

end TensorEngine.Ops
