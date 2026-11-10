/- Proofs for `tensor_engine/claims/filter_kernels.py`: the l1 distance of two geometric EMA kernels and the clock
   transfer of an EMA beta (gap transfer against power transfer). -/
import TensorEngine.Generated.FilterKernels
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Exponential

namespace TensorEngine

/-- Gaps g ≤ g': the kernels cross once, and the l1 distance is at most 2 (g' - g) / g. -/
lemma kernel_l1_ordered {g g' : ℝ} (n : ℕ) (hg : 0 < g) (hgg : g ≤ g') (hg' : g' ≤ 1) :
    ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * (g' - g) / g := by
  have hb : 0 ≤ 1 - g' := by linarith
  have hab : 1 - g' ≤ 1 - g := by linarith
  have hterm : ∀ j : ℕ, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤
      (g' - g) * (1 - g) ^ j + g' * ((1 - g) ^ j - (1 - g') ^ j) := fun j => by
    have h1 : (1 - g') ^ j ≤ (1 - g) ^ j := pow_le_pow_left₀ hb hab j
    have h2 : 0 ≤ (1 - g') ^ j := pow_nonneg hb j
    have h3 : 0 ≤ (1 - g) ^ j := pow_nonneg (by linarith) j
    rw [abs_le]
    constructor <;> nlinarith [mul_nonneg (sub_nonneg.2 hgg) h3, mul_nonneg (by linarith : 0 ≤ g') (sub_nonneg.2 h1)]
  refine (Finset.sum_le_sum fun j _ => hterm j).trans ?_
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_sub_distrib, geom_sum_eq (by linarith : 1 - g ≠ 1), geom_sum_eq (by linarith : 1 - g' ≠ 1)]
  have hg'0 : 0 < g' := hg.trans_le hgg
  have han : (1 - g) ^ n ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
  have hbn : (1 - g') ^ n ≤ (1 - g) ^ n := pow_le_pow_left₀ hb hab n
  have hbn0 : 0 ≤ (1 - g') ^ n := pow_nonneg hb n
  have e1 : ((1 - g) ^ n - 1) / (1 - g - 1) = (1 - (1 - g) ^ n) / g := by
    rw [show 1 - g - 1 = -g by ring, ← neg_div_neg_eq]; ring_nf
  have e2 : ((1 - g') ^ n - 1) / (1 - g' - 1) = (1 - (1 - g') ^ n) / g' := by
    rw [show 1 - g' - 1 = -g' by ring, ← neg_div_neg_eq]; ring_nf
  rw [e1, e2]
  have key : g' * ((1 - (1 - g) ^ n) / g - (1 - (1 - g') ^ n) / g') ≤ (g' - g) / g := by
    have : g' * ((1 - (1 - g) ^ n) / g - (1 - (1 - g') ^ n) / g') =
        (g' * (1 - (1 - g) ^ n) - g * (1 - (1 - g') ^ n)) / g := by field_simp
    rw [this]
    apply div_le_div_of_nonneg_right _ hg.le
    nlinarith [mul_nonneg hbn0 (sub_nonneg.2 hgg), mul_le_mul_of_nonneg_left hbn hg.le, mul_nonneg hg.le (sub_nonneg.2 hbn)]
  have key2 : (g' - g) * ((1 - (1 - g) ^ n) / g) ≤ (g' - g) / g := by
    rw [← mul_div_assoc]
    exact div_le_div_of_nonneg_right (mul_le_of_le_one_right (sub_nonneg.2 hgg) (by linarith [pow_nonneg (by linarith : 0 ≤ 1 - g) n])) hg.le
  calc _ ≤ (g' - g) / g + (g' - g) / g := add_le_add key2 key
    _ = 2 * (g' - g) / g := by ring

lemma kernel_l1 (g g' : ℝ) (n : ℕ) (hg : 0 < g) (hg' : 0 < g') (h1 : g ≤ 1) (h1' : g' ≤ 1) :
    ∑ j ∈ Finset.range n, |g * (1 - g) ^ j - g' * (1 - g') ^ j| ≤ 2 * |g - g'| / min g g' := by
  rcases le_total g g' with h | h
  · rw [min_eq_left h, abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h)]
    exact kernel_l1_ordered n hg h h1'
  · rw [min_eq_right h, abs_of_nonneg (sub_nonneg.2 h)]
    have := kernel_l1_ordered n hg' h h1
    simpa only [abs_sub_comm] using this

/-- (1 - q)^r = 1 - r q + O(q²), explicit constant. -/
lemma rpow_one_sub_taylor {r q : ℝ} (hr : 0 < r) (hq : 0 < q) (h : (8 * r + 4) * q ≤ 1) :
    |(1 - q) ^ r - (1 - r * q)| ≤ (4 * r ^ 2 + 2 * r) * q ^ 2 := by
  have hq4 : q ≤ 1 / 4 := by nlinarith
  have hrq : 2 * r * q ≤ 1 := by nlinarith
  have hq1 : |q| < 1 := by rw [abs_of_pos hq]; linarith
  have hlog := Real.abs_log_sub_add_sum_range_le hq1 1
  simp only [Finset.sum_range_one, zero_add, pow_one, Nat.cast_zero, div_one, abs_of_pos hq] at hlog
  rw [show q ^ (1 + 1) = q ^ 2 by ring] at hlog
  set e1 := q + Real.log (1 - q) with he1
  have he1b : |e1| ≤ 2 * q ^ 2 := by
    refine hlog.trans ?_
    rw [div_le_iff₀ (by linarith)]
    nlinarith [sq_nonneg q]
  set L := r * Real.log (1 - q) with hL
  have hLe : L = -(r * q) + r * e1 := by rw [hL, he1]; ring
  have hq2 : 2 * q ^ 2 ≤ q := by nlinarith
  have hLb2 : |L| ≤ 2 * r * q := by
    rw [hLe, abs_le]
    have h1 := mul_le_mul_of_nonneg_left (abs_le.1 he1b).1 hr.le
    have h2 := mul_le_mul_of_nonneg_left (abs_le.1 he1b).2 hr.le
    have h3 := mul_le_mul_of_nonneg_left hq2 hr.le
    constructor <;> nlinarith
  have hLb : |L| ≤ 1 := hLb2.trans hrq
  have hexp := Real.abs_exp_sub_one_sub_id_le hLb
  have hpow : (1 - q) ^ r = Real.exp L := by
    rw [Real.rpow_def_of_pos (by linarith), hL, mul_comm]
  rw [hpow]
  have hL2 : L ^ 2 ≤ 4 * r ^ 2 * q ^ 2 := by
    nlinarith [abs_nonneg L, sq_abs L]
  have hre : |r * e1| ≤ 2 * r * q ^ 2 := by
    rw [abs_mul, abs_of_pos hr]; nlinarith
  have : Real.exp L - (1 - r * q) = (Real.exp L - 1 - L) + r * e1 := by rw [hLe]; ring
  rw [this]
  refine (abs_add_le _ _).trans ?_
  nlinarith [hexp]

theorem sde_beta_clock_kernel_identity_holds : sde_beta_clock_kernel_identity := by
  refine ⟨fun g g' n hg hg' h1 h1' => kernel_l1 g g' n hg hg' h1 h1', fun r q hr hq h => ?_, 2, 1 / 100, by norm_num, by norm_num, by norm_num, ?_⟩
  have htay := rpow_one_sub_taylor hr hq h
  refine ⟨htay, fun n => ?_⟩
  set C := 4 * r ^ 2 + 2 * r with hC
  have hCq : C * q ≤ r / 2 := by
    have : (8 * r + 4) * q ≤ 1 := h
    nlinarith
  have hpow0 : 0 ≤ (1 - q) ^ r := Real.rpow_nonneg (by nlinarith) r
  have hrq1 : r * q ≤ 1 := by nlinarith
  have hd : |(1 - (1 - q) ^ r) - r * q| ≤ C * q ^ 2 := by
    rw [abs_sub_comm]; convert htay using 2; ring
  have hd' := abs_le.1 hd
  have hrqp : 0 < r * q := mul_pos hr hq
  have hg' : r * q / 2 ≤ 1 - (1 - q) ^ r := by nlinarith [hd'.1, hCq, sq_nonneg q, mul_nonneg hq.le hq.le]
  have hmin : r * q / 2 ≤ min (r * q) (1 - (1 - q) ^ r) := le_min (by linarith) hg'
  refine (kernel_l1 _ _ n hrqp (by linarith) hrq1 (by linarith)).trans ?_
  have hnum : 2 * |r * q - (1 - (1 - q) ^ r)| ≤ 2 * (C * q ^ 2) := by
    rw [abs_sub_comm]; linarith
  calc 2 * |r * q - (1 - (1 - q) ^ r)| / min (r * q) (1 - (1 - q) ^ r)
      ≤ 2 * (C * q ^ 2) / (r * q / 2) :=
        div_le_div₀ (by positivity) hnum (by positivity) hmin
    _ = (16 * r + 8) * q := by rw [hC]; field_simp; ring
  · norm_num [Real.rpow_two]

end TensorEngine
