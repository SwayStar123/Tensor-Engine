/- The tanh-approximated GELU (`TensorEngine/Ops/GeluTanh.lean`) over ℝ. -/
import TensorEngine.Ops.GeluTanh
import TensorEngine.OpsReal

namespace TensorEngine.Ops

theorem geluTanh_real (x : ℝ) :
    geluTanh x = x / 2 * (1 + Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x)))) := by
  simp [geluTanh, geluTanhBeta, geluTanhKappa]

theorem geluTanhVjp_real (dy x : ℝ) :
    geluTanhVjp dy x =
      dy * ((1 + Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x)))) / 2
        + x / 2 * ((1 - Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x))) ^ 2)
        * (7978845608028654 / 10000000000000000 * (1 + 44715 / 1000000 * (3 * x ^ 2))))) := by
  simp only [geluTanhVjp, geluTanhBeta, geluTanhKappa, ofNat_real, tanh_real]
  push_cast
  ring

end TensorEngine.Ops
