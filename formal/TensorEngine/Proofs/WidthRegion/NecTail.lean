import TensorEngine.Proofs.WidthRegion.Empirical
import TensorEngine.Proofs.WidthRegion.Anticonc

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
open TensorEngine.Programs (stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

lemma memLp_pow_gauss (m : ℕ) : MemLp (fun x : ℝ => x ^ m) 2 (gaussianReal 0 1) :=
  Limits.memLp_two_of_growth (f := fun x : ℝ => x ^ m) (by fun_prop) (C := 1) (p := m)
    (fun x => by simp [abs_pow]) 1

lemma integral_abs_pow_sq (m : ℕ) : ∫ x, |x ^ m| ^ 2 ∂gaussianReal 0 1 = gmom (2 * m) := by
  unfold gmom
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only [sq_abs, ← pow_mul]
  rw [mul_comm]

/-- Chebyshev for the empirical m-th moment at scale t / √b. -/
lemma emom_tail (hb : 0 < b) (m : ℕ) {t : ℝ} (ht : 0 < t) :
    stdPi b {z | t / √(b : ℝ) ≤ |emom b z m - gmom m|} ≤ ENNReal.ofReal (16 * gmom (2 * m) / t ^ 2) := by
  have hb' : (0 : ℝ) < b := Nat.cast_pos.2 hb
  have hτ : 0 < t / √(b : ℝ) := div_pos ht (Real.sqrt_pos.2 hb')
  have h := TensorEngine.Rate.iid_average_tail_even (gaussianReal 0 1) (fun x : ℝ => x ^ m)
    (s := 1) one_pos (by simpa using memLp_pow_gauss m) hτ hb
  refine h.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  simp only [mul_one, pow_one, Nat.cast_one]
  simp only [integral_abs_pow_sq]
  rw [div_pow, Real.sq_sqrt hb'.le]
  field_simp
  ring


/-- With probability at least 1/2 every empirical moment up to d is within t/√b of its mean. -/
lemma goodZ (d : ℕ) : ∃ t : ℝ, 0 < t ∧ ∀ b : ℕ, 0 < b →
    (1 : ℝ) / 2 ≤ (stdPi b {z | ∀ m ∈ range (d + 1), |emom b z m - gmom m| < t / √(b : ℝ)}).toReal := by
  set S0 := ∑ m ∈ range (d + 1), gmom (2 * m) with hS0def
  have hS0 : 0 ≤ S0 := sum_nonneg fun m _ => gmom_nonneg _
  refine ⟨√(32 * S0 + 1), Real.sqrt_pos.2 (by positivity), fun b hb => ?_⟩
  set t := √(32 * S0 + 1) with htdef
  have ht : 0 < t := Real.sqrt_pos.2 (by positivity)
  have ht2 : t ^ 2 = 32 * S0 + 1 := Real.sq_sqrt (by positivity)
  have hmeas (m : ℕ) : MeasurableSet {z : Fin b → ℝ | t / √(b : ℝ) ≤ |emom b z m - gmom m|} := by
    refine measurableSet_le measurable_const (continuous_abs.measurable.comp ?_)
    unfold emom
    fun_prop
  have hbad : stdPi b (⋃ m ∈ range (d + 1), {z : Fin b → ℝ | t / √(b : ℝ) ≤ |emom b z m - gmom m|}) ≤
      ENNReal.ofReal (1 / 2) := by
    refine (measure_biUnion_finset_le _ _).trans ?_
    calc ∑ m ∈ range (d + 1), stdPi b {z : Fin b → ℝ | t / √(b : ℝ) ≤ |emom b z m - gmom m|}
        ≤ ∑ m ∈ range (d + 1), ENNReal.ofReal (16 * gmom (2 * m) / t ^ 2) :=
          sum_le_sum fun m _ => emom_tail hb m ht
      _ = ENNReal.ofReal (∑ m ∈ range (d + 1), 16 * gmom (2 * m) / t ^ 2) :=
          (ENNReal.ofReal_sum_of_nonneg fun m _ => by
            have := gmom_nonneg (2 * m)
            positivity).symm
      _ ≤ ENNReal.ofReal (1 / 2) := by
          refine ENNReal.ofReal_le_ofReal ?_
          rw [← Finset.sum_div, ← Finset.mul_sum, div_le_iff₀ (by positivity), ht2]
          rw [← hS0def]
          linarith
  have hgood : {z : Fin b → ℝ | ∀ m ∈ range (d + 1), |emom b z m - gmom m| < t / √(b : ℝ)} =
      (⋃ m ∈ range (d + 1), {z : Fin b → ℝ | t / √(b : ℝ) ≤ |emom b z m - gmom m|})ᶜ := by
    ext z
    simp
  rw [hgood]
  have hU : MeasurableSet (⋃ m ∈ range (d + 1),
      {z : Fin b → ℝ | t / √(b : ℝ) ≤ |emom b z m - gmom m|}) :=
    Finset.measurableSet_biUnion _ fun m _ => hmeas m
  rw [prob_compl_eq_one_sub hU, ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top]
  have := ENNReal.toReal_mono ENNReal.ofReal_ne_top hbad
  rw [ENNReal.toReal_ofReal (by norm_num)] at this
  simp only [ENNReal.toReal_one]
  linarith

/-- The empirical mean of |g_i| exceeds its mean by 1 with probability at most 16/a. -/
lemma absAvg_upper_tail (a : ℕ) (ha : 0 < a) :
    stdPi a {g | 1 ≤ |(∑ i, |g i|) / a - absMean|} ≤ ENNReal.ofReal (16 / a) := by
  have h := TensorEngine.Rate.iid_average_tail_even (gaussianReal 0 1) (fun x : ℝ => |x|)
    (s := 1) one_pos (by simpa using memLp_abs_gauss) one_pos ha
  refine h.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  simp only [abs_abs, sq_abs, mul_one, pow_one, Nat.cast_one, one_pow]
  rw [TensorEngine.integral_sq_gaussianReal_zero]
  norm_num

end TensorEngine.WidthRegion
