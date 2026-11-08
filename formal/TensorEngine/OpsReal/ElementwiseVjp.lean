/- `Ops/ElementwiseVjp.lean`'s maps over ℝ: bridge lemmas to Mathlib's functions. -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Ops.ElementwiseVjp
import TensorEngine.OpsReal.Elementwise

namespace TensorEngine.Ops

theorem absAct_real (x : ℝ) : absAct x = |x| := by
  unfold absAct
  split_ifs with h
  · exact (abs_of_neg h).symm
  · exact (abs_of_nonneg (not_lt.mp h)).symm

theorem absVjp_real (dy x : ℝ) : absVjp dy x = dy * Real.sign x := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [absVjp, h, h.not_gt, Real.sign_of_neg h]
  · simp [absVjp, h]
  · simp [absVjp, h, Real.sign_of_pos h]

theorem expVjp_real (dy x : ℝ) : expVjp dy x = dy * Real.exp x := rfl

theorem leakyRelu_real (s x : ℝ) : leakyRelu s x = if 0 < x then x else x * s := rfl

theorem leakyReluVjp_real (s dy x : ℝ) : leakyReluVjp s dy x = if 0 < x then dy else dy * s := rfl

theorem sqrtAct_real (x : ℝ) : sqrtAct x = Real.sqrt x := rfl

theorem sqrtVjp_real (dy x : ℝ) : sqrtVjp dy x = dy / (2 * Real.sqrt x) := by
  simp [sqrtVjp]

end TensorEngine.Ops
