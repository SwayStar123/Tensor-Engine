/- `Ops/ElementwiseVjp.lean`'s backward maps over ℝ: bridge lemmas to Mathlib's `Real.sign` and `Real.exp`. -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Ops.ElementwiseVjp
import TensorEngine.OpsReal

namespace TensorEngine.Ops

theorem absVjp_real (dy x : ℝ) : absVjp dy x = dy * Real.sign x := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [absVjp, h, h.not_gt, Real.sign_of_neg h]
  · simp [absVjp, h]
  · simp [absVjp, h, Real.sign_of_pos h]

theorem expVjp_real (dy x : ℝ) : expVjp dy x = dy * Real.exp x := rfl

end TensorEngine.Ops
