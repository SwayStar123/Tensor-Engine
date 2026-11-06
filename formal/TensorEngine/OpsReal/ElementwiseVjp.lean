/- `Ops/ElementwiseVjp.lean`'s maps over ℝ: bridge lemmas to Mathlib's functions. -/
import Mathlib.Basic.Real.Sign
import TensorEngine.Ops.ElementwiseVjp
import TensorEngine.OpsReal.Elementwise
import TensorEngine.OpsReal.Gates
import TensorEngine.OpsReal.GeluTanh

namespace TensorEngine.Ops

theorem identityVjp_real (dy x : ℝ) : identityVjp dy x = dy := rfl

theorem absVjp_real (dy x : ℝ) : absVjp dy x = dy * Real.sign x := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [absVjp, h, h.not_gt, Real.sign_of_neg h]
  · simp [absVjp, h]
  · simp [absVjp, h, Real.sign_of_pos h]

theorem expVjp_real (dy x : ℝ) : expVjp dy x = dy * Real.exp x := rfl

/-- ATen's x min(max(x + 3, 0), 6) / 6 is x `hardSigmoid` x. -/
theorem hardSwish_real (x : ℝ) : hardSwish x = x * hardSigmoid x := by
  simp only [hardSwish, hardSigmoid_real, ofNat_real]
  push_cast
  rcases le_total (x + 3) 0 with h | h
  · rw [max_eq_right h, max_eq_right (by linarith : x / 6 + 1 / 2 ≤ 0), min_eq_left (by norm_num : (0 : ℝ) ≤ 6),
      min_eq_left (by norm_num : (0 : ℝ) ≤ 1)]
    ring
  rw [max_eq_left h, max_eq_left (by linarith : 0 ≤ x / 6 + 1 / 2)]
  rcases le_total (x + 3) 6 with h6 | h6
  · rw [min_eq_left h6, min_eq_left (by linarith : x / 6 + 1 / 2 ≤ 1)]
    ring
  · rw [min_eq_right h6, min_eq_right (by linarith : 1 ≤ x / 6 + 1 / 2)]
    ring

theorem hardSwishVjp_real (dy x : ℝ) :
    hardSwishVjp dy x = if -3 < x then (if x < 3 then dy * (x / 3 + 1 / 2) else dy) else 0 := by
  simp [hardSwishVjp]

theorem geluTanhVjp_real (dy x : ℝ) :
    geluTanhVjp dy x = dy * ((1 + Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x))))
      / 2 + x / 2 * (1 - Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x))) *
        Real.tanh (7978845608028654 / 10000000000000000 * (x + 44715 / 1000000 * (x * x * x)))) *
        (7978845608028654 / 10000000000000000) * (1 + 3 * (44715 / 1000000) * (x * x))) := by
  simp [geluTanhVjp, geluTanhBeta, geluTanhKappa]

theorem sinVjp_real (dy x : ℝ) : sinVjp dy x = dy * Real.cos x := rfl

theorem boundedDecayVjp_real (dy x : ℝ) :
    boundedDecayVjp dy x =
      (if Real.exp (-5 * Real.sigmoid x) < 1 - 1 / 16777216 then dy
        else if 1 - 1 / 16777216 < Real.exp (-5 * Real.sigmoid x) then 0 else dy / 2)
        * Real.exp (-5 * Real.sigmoid x) * -5 * (1 - Real.sigmoid x) * Real.sigmoid x := by
  simp [boundedDecayVjp, sigmoidVjp_real, sigmoid_real]

theorem leakyRelu_real (s x : ℝ) : leakyRelu s x = if 0 < x then x else x * s := rfl

theorem leakyReluVjp_real (s dy x : ℝ) : leakyReluVjp s dy x = if 0 < x then dy else dy * s := rfl

theorem sqrtAct_real (x : ℝ) : sqrtAct x = Real.sqrt x := rfl

theorem sqrtVjp_real (dy x : ℝ) : sqrtVjp dy x = dy / (2 * Real.sqrt x) := by
  simp [sqrtVjp]

end TensorEngine.Ops
