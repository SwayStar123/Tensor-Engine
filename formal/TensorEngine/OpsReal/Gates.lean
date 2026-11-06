/- The gate and score activations (`TensorEngine/Ops/Gates.lean`) over ℝ: bridge lemmas and their positivity. -/
import TensorEngine.Ops.Gates
import TensorEngine.OpsReal

namespace TensorEngine.Ops

noncomputable instance : ScalarLog1p ℝ := ⟨fun u => Real.log (1 + u)⟩

theorem softplus_real (x : ℝ) : softplus x = if 20 < x then x else Real.log (1 + Real.exp x) := by
  simp [softplus, ScalarLog1p.log1p]

theorem sqrtSoftplus_real (x : ℝ) : sqrtSoftplus x = Real.sqrt (softplus x) := rfl

theorem softplusVjp_real (dy x : ℝ) :
    softplusVjp dy x = if 20 < x then dy else dy * Real.exp x / (Real.exp x + 1) := by
  simp [softplusVjp]

theorem sqrtSoftplusVjp_real (dy x : ℝ) :
    sqrtSoftplusVjp dy x = softplusVjp (dy / (2 * Real.sqrt (softplus x))) x := by
  simp [sqrtSoftplusVjp, sqrtSoftplus_real]

theorem boundedDecay_real (x : ℝ) :
    boundedDecay x = min (Real.exp ((-5 : ℝ) * sigmoid x)) (1 - (1 : ℝ) / 16777216) := by
  simp [boundedDecay]

theorem boundedDecayVjp_real (dy x : ℝ) :
    boundedDecayVjp dy x =
      (if Real.exp (-5 * sigmoid x) < 1 - 1 / 16777216 then dy
        else if 1 - 1 / 16777216 < Real.exp (-5 * sigmoid x) then 0 else dy / 2)
      * Real.exp (-5 * sigmoid x) * -5 * (1 - sigmoid x) * sigmoid x := by
  simp [boundedDecayVjp]

theorem softplus_pos (x : ℝ) : 0 < softplus x := by
  rw [softplus_real]
  split_ifs with h
  · linarith
  · exact Real.log_pos (by linarith [Real.exp_pos x])

theorem sqrtSoftplus_pos (x : ℝ) : 0 < sqrtSoftplus x := Real.sqrt_pos.mpr (softplus_pos x)

theorem boundedDecay_pos (x : ℝ) : 0 < boundedDecay x := by
  rw [boundedDecay_real]
  exact lt_min (Real.exp_pos _) (by norm_num)

end TensorEngine.Ops
