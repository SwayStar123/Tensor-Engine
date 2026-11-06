/- Uniform estimates for the constants used in Sinkhorn sensitivity. -/
import TensorEngine.Proofs.SinkhornSensitivity.Constants
import Mathlib

namespace TensorEngine.SinkhornSensitivity

/-- The row-ratio constant is at least one for nonnegative logits. -/
theorem sinkR_ge_one {H : ℝ} (hH : 0 ≤ H) : 1 ≤ sinkR H := by
  rw [sinkR, ← Real.exp_zero]
  exact Real.exp_le_exp.mpr (by linarith)

/-- Elementary bounds and the complementary-gap formula for `sinkTau`. -/
theorem sinkTau_bounds {H : ℝ} (hH : 0 ≤ H) :
    0 ≤ sinkTau H ∧ sinkTau H < 1 ∧
      1 - sinkTau H = 2 / (sinkR H + 1) := by
  have hR := sinkR_ge_one hH
  have hp : 0 < sinkR H + 1 := by linarith
  simp only [sinkTau]
  constructor
  · exact div_nonneg (by linarith) (le_of_lt hp)
  constructor
  · apply (div_lt_one hp).2
    linarith
  · field_simp
    ring

private lemma sinkR_pos (H : ℝ) : 0 < sinkR H := Real.exp_pos _

private lemma sinkD_nonneg {ε H : ℝ} (hε : 0 < ε) (hε1 : ε < 1)
    (hH : 0 ≤ H) : 0 ≤ sinkD ε H := by
  have hlogR : Real.log (sinkR H) = 2 * H := by
    simp [sinkR]
  have hlog : 0 ≤ -Real.log (1 - ε) := by
    rw [neg_nonneg]
    exact Real.log_nonpos (by linarith) (by linarith)
  rw [sinkD, hlogR]
  exact add_nonneg (by positivity) (le_trans hlog (le_max_left _ _))

/-- The interval width admits an epsilon-independent upper bound. -/
theorem sinkD_le {ε H : ℝ} (hH : 0 ≤ H) (hε : 0 < ε) (hε2 : ε ≤ 1 / 2) :
    0 ≤ sinkD ε H ∧
      sinkD ε H ≤ Real.log (sinkR H * (sinkR H + 2)) := by
  have hR := sinkR_ge_one hH
  have hRp : 0 < sinkR H := sinkR_pos H
  have he1 : ε < 1 := by linarith
  have hlogR : Real.log (sinkR H) = 2 * H := by simp [sinkR]
  have ha : -Real.log (1 - ε) ≤ Real.log (sinkR H + 2) := by
    rw [← Real.log_inv]
    apply Real.log_le_log (by positivity)
    rw [inv_eq_one_div]
    apply (div_le_iff₀ (by linarith : 0 < 1 - ε)).2
    nlinarith
  have hb : Real.log (1 + ε * sinkR H) ≤ Real.log (sinkR H + 2) := by
    apply Real.log_le_log (by positivity)
    nlinarith
  constructor
  · exact sinkD_nonneg hε he1 hH
  · rw [sinkD, Real.log_mul hRp.ne' (by linarith : sinkR H + 2 ≠ 0)]
    linarith [max_le ha hb]

/-- The marginal floor is uniformly bounded below. -/
theorem sinkFloor_ge {ε H : ℝ} (hH : 0 ≤ H) (hε : 0 < ε) (hε2 : ε ≤ 1 / 2) :
    1 / (2 * sinkR H * (sinkR H + 2)) ≤ sinkFloor ε H ∧
      sinkFloor ε H ≤ 1 := by
  have hD := sinkD_le hH hε hε2
  have hR := sinkR_ge_one hH
  have hp : 0 < sinkR H * (sinkR H + 2) := mul_pos (sinkR_pos H) (by linarith)
  have hexp : 1 / (sinkR H * (sinkR H + 2)) ≤ Real.exp (-sinkD ε H) := by
    rw [Real.exp_neg, one_div]
    have hecomp : Real.exp (sinkD ε H) ≤ sinkR H * (sinkR H + 2) := by
      calc
        Real.exp (sinkD ε H) ≤ Real.exp (Real.log (sinkR H * (sinkR H + 2))) :=
          Real.exp_le_exp.mpr hD.2
        _ = sinkR H * (sinkR H + 2) := Real.exp_log hp
    exact (inv_le_inv₀ hp (Real.exp_pos _)).2 hecomp
  constructor
  · rw [sinkFloor]
    have he : 1 / 2 ≤ 1 - ε := by linarith
    calc
      1 / (2 * sinkR H * (sinkR H + 2)) = (1 / 2) * (1 / (sinkR H * (sinkR H + 2))) := by
        field_simp
      _ ≤ (1 - ε) * Real.exp (-sinkD ε H) :=
        mul_le_mul he hexp (by positivity) (by linarith)
  · rw [sinkFloor]
    have he : 1 - ε ≤ 1 := by linarith
    have hx : Real.exp (-sinkD ε H) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by linarith [hD.1])
    nlinarith [Real.exp_pos (-sinkD ε H)]

/-- General positivity and upper bounds for the marginal floor. -/
theorem sinkFloor_general {ε H : ℝ} (hε : 0 < ε) (hε1 : ε < 1) (hH : 0 ≤ H) :
    0 < sinkFloor ε H ∧ sinkFloor ε H + ε ≤ 1 := by
  have hD := sinkD_nonneg hε hε1 hH
  have hm : -Real.log (1 - ε) ≤
      max (-Real.log (1 - ε)) (Real.log (1 + ε * sinkR H)) := le_max_left _ _
  have hbound : sinkD ε H ≥ -Real.log (1 - ε) := by
    rw [sinkD]
    have : 0 ≤ Real.log (sinkR H) := Real.log_nonneg (sinkR_ge_one hH)
    linarith
  constructor
  · rw [sinkFloor]
    positivity
  · rw [sinkFloor]
    have hx : Real.exp (-sinkD ε H) ≤ 1 := by
      rw [← Real.exp_zero]
      exact Real.exp_le_exp.mpr (by linarith)
    nlinarith [Real.exp_pos (-sinkD ε H)]

/-- General positivity and upper bounds for the contraction gap. -/
theorem sinkGap_general {ε H : ℝ} (hε : 0 < ε) (hε1 : ε < 1) (hH : 0 ≤ H) :
    0 < sinkGap ε H ∧ sinkGap ε H ≤ 1 := by
  have hf := sinkFloor_general hε hε1 hH
  have ht := sinkTau_bounds hH
  rw [sinkGap]
  have hd : 0 < sinkFloor ε H + ε := by linarith
  have hr : 0 < sinkFloor ε H / (sinkFloor ε H + ε) := div_pos hf.1 hd
  have hr1 : sinkFloor ε H / (sinkFloor ε H + ε) ≤ 1 := (div_le_one hd).2 (by linarith)
  constructor
  · have hc : 0 < 1 - sinkTau H := by
      rw [ht.2.2]
      exact div_pos (by norm_num) (by linarith [sinkR_ge_one hH])
    exact mul_pos (sq_pos_of_pos hr) hc
  · nlinarith [sq_nonneg (sinkFloor ε H / (sinkFloor ε H + ε))]

/-- General bounds for the contraction factor. -/
theorem sinkQ_general {ε H : ℝ} (hε : 0 < ε) (hε1 : ε < 1) (hH : 0 ≤ H) :
    0 ≤ sinkQ ε H ∧ sinkQ ε H < 1 := by
  rw [sinkQ]
  have hg := sinkGap_general hε hε1 hH
  constructor <;> linarith

/-- The interval width is nonnegative in the general epsilon range. -/
theorem sinkD_general {ε H : ℝ} (hε : 0 < ε) (hε1 : ε < 1) (hH : 0 ≤ H) :
    0 ≤ sinkD ε H := sinkD_nonneg hε hε1 hH

/-- The contraction gap has an epsilon-independent lower bound. -/
theorem sinkGap_ge {ε H : ℝ} (hH : 0 ≤ H) (hε : 0 < ε) (hε2 : ε ≤ 1 / 2) :
    2 / (sinkR H + 1) ^ 5 ≤ sinkGap ε H ∧ sinkGap ε H ≤ 1 := by
  have hf := sinkFloor_ge hH hε hε2
  have ht := sinkTau_bounds hH
  have hR := sinkR_ge_one hH
  have he1 : ε < 1 := by linarith
  have hg := sinkGap_general hε he1 hH
  have hfloorpos := (sinkFloor_general hε he1 hH).1
  have hden : 0 < sinkFloor ε H + ε := by linarith
  have hratio : 1 / (sinkR H + 1) ^ 2 ≤ sinkFloor ε H / (sinkFloor ε H + ε) := by
    apply (div_le_div_iff₀ (by positivity : 0 < (sinkR H + 1) ^ 2) hden).2
    have hbase := hf.1
    have hp : 0 < 2 * sinkR H * (sinkR H + 2) := by positivity
    change 1 / (2 * sinkR H * (sinkR H + 2)) ≤ sinkFloor ε H at hbase
    have hbase' : 1 ≤ (2 * sinkR H * (sinkR H + 2)) * sinkFloor ε H := by
      simpa [mul_comm] using (div_le_iff₀ hp).mp hbase
    nlinarith [sq_nonneg (sinkR H - 1)]
  rw [sinkGap, ht.2.2]
  constructor
  · have hs := mul_self_le_mul_self (by positivity : 0 ≤ 1 / (sinkR H + 1) ^ 2) hratio
    have hp : 0 < sinkR H + 1 := by linarith
    calc
      2 / (sinkR H + 1) ^ 5 = (1 / (sinkR H + 1) ^ 2) ^ 2 * (2 / (sinkR H + 1)) := by field_simp
      _ ≤ (sinkFloor ε H / (sinkFloor ε H + ε)) ^ 2 * (2 / (sinkR H + 1)) :=
        mul_le_mul_of_nonneg_right (by simpa [pow_two] using hs) (by positivity)
  · simpa only [sinkGap, ht.2.2] using hg.2

/-- The uniform gap also gives uniform bounds for the contraction factor. -/
theorem sinkQ_uniform {ε H : ℝ} (hH : 0 ≤ H) (hε : 0 < ε) (hε2 : ε ≤ 1 / 2) :
    0 ≤ sinkQ ε H ∧ sinkQ ε H ≤ 1 - 2 / (sinkR H + 1) ^ 5 := by
  have hg := sinkGap_ge hH hε hε2
  rw [sinkQ]
  constructor <;> linarith

#print axioms sinkR_ge_one
#print axioms sinkTau_bounds
#print axioms sinkD_le
#print axioms sinkFloor_ge
#print axioms sinkGap_ge
#print axioms sinkQ_uniform
#print axioms sinkFloor_general
#print axioms sinkGap_general
#print axioms sinkQ_general
#print axioms sinkD_general

end TensorEngine.SinkhornSensitivity
