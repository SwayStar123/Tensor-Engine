/- An absolute Gaussian-network bound at the square-root depth scale, without a relative-error guarantee. -/
import TensorEngine.Proofs.BlockDepthTwo.HalfProbability
import TensorEngine.Proofs.BlockDepthTwo.HalfRates
import TensorEngine.Proofs.BlockDepthTwo.Witness

open MeasureTheory

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs Programs.ResNet

lemma half_witness_gain : intervalGain (1 / 64) 8 1 ≤ 4 := by
  have hlog : (33 / 64 : ℝ) ≤ Real.log 2 := by linarith [Real.log_two_gt_d9]
  have he := Real.exp_le_exp.mpr hlog
  rw [Real.exp_log (by norm_num : (0 : ℝ) < 2)] at he
  norm_num [intervalGain] at he ⊢
  linarith

lemma half_witness_constant :
    halfGapConstant (1 / 64) 1 1 8 (intervalGain (1 / 64) 8 1) 1 ≤ 243 / 1024 := by
  let M := intervalGain (1 / 64) 8 1
  have hM : 0 ≤ M := by unfold M intervalGain; positivity
  have hM4 : M ≤ 4 := half_witness_gain
  have harg : M * (M ^ 2 / 16 + M ^ 4 / 4096) ≤ (5 : ℝ) := by
    calc _ ≤ 4 * ((4 : ℝ) ^ 2 / 16 + 4 ^ 4 / 4096) := by gcongr
      _ ≤ 5 := by norm_num
  have he : Real.exp (M * (M ^ 2 / 16 + M ^ 4 / 4096)) ≤ 243 := by
    calc _ ≤ Real.exp 5 := Real.exp_le_exp.mpr harg
      _ = Real.exp 1 ^ 5 := by rw [← Real.exp_nat_mul]; norm_num
      _ ≤ 243 := by nlinarith [pow_le_pow_left₀ (Real.exp_pos 1).le Real.exp_one_lt_three.le 5]
  have hM2 : M ^ 2 ≤ 16 := by nlinarith [sq_nonneg (4 - M)]
  have hb : M ^ 2 * Real.exp (M * (M ^ 2 / 16 + M ^ 4 / 4096)) * M ^ 2 / 262144
      ≤ (16 : ℝ) * 243 * 16 / 262144 := by gcongr
  change halfGapConstant (1 / 64) 1 1 8 M 1 ≤ _
  convert hb using 1
  · norm_num [halfGapConstant]
    ring_nf
  · norm_num

lemma half_witness_interval_tail : intervalTail (1 / 64) 8 1 1024 1024 ≤ 1 / 1000 := by
  have he := intervalTail_eight (1 / 64) 8 (by norm_num) (by norm_num) 1024 (by norm_num)
  norm_num only at he
  rw [he]
  have hq : (5 : ℝ) * Real.exp (-4) ≤ 1 / 2 := by
    have h16 : (16 : ℝ) ≤ Real.exp 4 := by
      calc (16 : ℝ) = 2 ^ 4 := by norm_num
        _ ≤ Real.exp 1 ^ 4 := pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_two.le 4
        _ = Real.exp 4 := by rw [← Real.exp_nat_mul]; norm_num
    rw [Real.exp_neg, ← div_eq_mul_inv]
    exact (div_le_iff₀ (Real.exp_pos 4)).mpr (by linarith)
  calc (1050625 : ℝ) * (5 * Real.exp (-4)) ^ 1024
      ≤ (1050625 : ℝ) * (1 / 2) ^ 1024 := by gcongr
    _ ≤ (1050625 : ℝ) * (1 / 2) ^ 32 := mul_le_mul_of_nonneg_left
      (pow_le_pow_of_le_one (by norm_num) (by norm_num) (by norm_num : 32 ≤ 1024)) (by norm_num)
    _ ≤ 1 / 1000 := by norm_num

lemma half_witness_moment : Real.sqrt (Real.exp ((1 / 64 : ℝ) ^ 2)) ≤ 2 := by
  apply (Real.sqrt_le_iff).mpr
  refine ⟨by norm_num, ?_⟩
  have h : Real.exp ((1 / 64 : ℝ) ^ 2) ≤ Real.exp 1 := Real.exp_le_exp.mpr (by norm_num)
  nlinarith [Real.exp_one_lt_three]

/-- An absolute output-error bound at width and depth 1024; the threshold need not resolve the step effect. -/
theorem half_actualSGD_gaussian_network_witness :
    matsLaw (2 * 1024) 1024 {W | (1 / 10 : ℝ) ≤
      halfLossSGDGap (1 / 64) 1 id (fun _ => 1) (fun _ => 1) W} ≤ ENNReal.ofReal (1 / 100) := by
  have hp : matsLaw (2 * 1024) 1024 {W | (1 / 10 : ℝ) ≤
      halfLossSGDGap (1 / 64) 1 id (fun _ => 1) (fun _ => 1) W} ≤
      ENNReal.ofReal (2048 * (81 * Real.exp (-8)) ^ 1024) +
      ENNReal.ofReal (intervalTail (1 / 64) 8 1 1024 1024) +
      ENNReal.ofReal ((halfGapConstant (1 / 64) 1 1 8 (intervalGain (1 / 64) 8 1) 1 *
        Real.sqrt (Real.exp ((1 / 64 : ℝ) ^ 2)) / (1 / 10)) / 1024) := by
    have h := half_actualSGD_probability_le (n := 1024) (L := 1024) (c0 := 1 / 64) (η := 1)
      (H := 1) (K := 1) (anet := 1 / 4) (t := 4) (s := 1) (ε := 1 / 10)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      id differentiable_id (fun _ => by simp) (fun _ => 1) (fun _ => 1)
      (ones_nrm (by norm_num)).le (ones_nrm (by norm_num)).le
    have hsqrt : Real.sqrt (1048576 : ℝ) = 1024 := by
      rw [show (1048576 : ℝ) = 1024 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    convert h using 1 <;> norm_num [hsqrt]
  have htail : (2048 : ℝ) * (81 * Real.exp (-8)) ^ 1024 ≤ 1 / 1000 := by
    calc _ ≤ 2048 * (1 / 2 : ℝ) ^ 1024 := by gcongr; exact witness_q
      _ ≤ 2048 * (1 / 2 : ℝ) ^ 24 := mul_le_mul_of_nonneg_left
        (pow_le_pow_of_le_one (by norm_num) (by norm_num) (by norm_num : 24 ≤ 1024)) (by norm_num)
      _ ≤ 1 / 1000 := by norm_num
  have hC : 0 ≤ halfGapConstant (1 / 64) 1 1 8 (intervalGain (1 / 64) 8 1) 1 := by
    unfold halfGapConstant
    positivity
  have hrem : (halfGapConstant (1 / 64) 1 1 8 (intervalGain (1 / 64) 8 1) 1 *
      Real.sqrt (Real.exp ((1 / 64 : ℝ) ^ 2)) / (1 / 10)) / 1024 ≤ 1 / 200 := by
    calc _ ≤ ((243 / 1024 : ℝ) * 2 / (1 / 10)) / 1024 := by
          gcongr
          · exact half_witness_constant
          · exact half_witness_moment
      _ ≤ 1 / 200 := by norm_num
  refine hp.trans ((add_le_add (add_le_add (ENNReal.ofReal_le_ofReal htail)
    (ENNReal.ofReal_le_ofReal half_witness_interval_tail)) (ENNReal.ofReal_le_ofReal hrem)).trans ?_)
  rw [← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 1000)
    (by norm_num : (0 : ℝ) ≤ 1 / 1000),
    ← ENNReal.ofReal_add (by norm_num : (0 : ℝ) ≤ 1 / 1000 + 1 / 1000)
    (by norm_num : (0 : ℝ) ≤ 1 / 200)]
  exact ENNReal.ofReal_le_ofReal (by norm_num)

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.half_actualSGD_gaussian_network_witness
