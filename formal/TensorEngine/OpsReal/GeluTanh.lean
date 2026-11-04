/- The tanh-approximated GELU (`TensorEngine/Ops/GeluTanh.lean`) over ℝ. -/
import TensorEngine.Ops.GeluTanh
import TensorEngine.OpsReal

namespace TensorEngine.Ops

theorem geluTanh_real (x : ℝ) :
    geluTanh x = x / 2 * (1 + Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x)))) := by
  simp [geluTanh, geluTanhBeta, geluTanhKappa]

end TensorEngine.Ops
