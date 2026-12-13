import TensorEngine.Proofs.WidthRegion.Statement
import TensorEngine.Proofs.Limits.Gaussian

open MeasureTheory ProbabilityTheory Finset
open TensorEngine.Programs (stdG stdPi)

noncomputable section

namespace TensorEngine.WidthRegion

/-- The l-th moment of the standard normal. -/
def gmom (l : ℕ) : ℝ := ∫ t, t ^ l ∂gaussianReal 0 1

lemma integrable_pow_gauss (l : ℕ) : Integrable (fun t : ℝ => t ^ l) (gaussianReal 0 1) :=
  (Limits.integrable_abs_pow_gaussian l 1).mono' (by fun_prop)
    (Filter.Eventually.of_forall fun t => by simp [abs_pow])

lemma gmom_odd {l : ℕ} (hl : Odd l) : gmom l = 0 := by
  have h : ∫ t, t ^ l ∂gaussianReal 0 1 = ∫ t, (-t) ^ l ∂gaussianReal 0 1 := by
    conv_lhs => rw [← neg_zero, ← gaussianReal_map_neg (μ := 0) (v := 1)]
    rw [integral_map (by fun_prop) (by fun_prop)]
  simp only [hl.neg_pow, integral_neg] at h
  unfold gmom
  linarith

lemma gmom_even_nonneg {l : ℕ} (hl : Even l) : 0 ≤ gmom l :=
  integral_nonneg fun t => hl.pow_nonneg t

lemma gmom_zero : gmom 0 = 1 := by simp [gmom]

lemma gmom_one : gmom 1 = 0 := gmom_odd odd_one

lemma gmom_nonneg_of_even_sub {d m : ℕ} (hd : Even d) (hm : m ≤ d) : 0 ≤ gmom (d - m) := by
  rcases Nat.even_or_odd m with h | h
  · exact gmom_even_nonneg (Nat.Even.sub hd h)
  · rw [gmom_odd (Nat.Even.sub_odd hm hd h)]

/-- E (x + G)^d as a function of the shift x. -/
def Qstar (d : ℕ) (x : ℝ) : ℝ := ∫ t, (x + t) ^ d ∂gaussianReal 0 1

lemma Qstar_eq (d : ℕ) (x : ℝ) :
    Qstar d x = ∑ m ∈ range (d + 1), x ^ m * gmom (d - m) * d.choose m := by
  unfold Qstar gmom
  simp_rw [add_pow]
  rw [integral_finset_sum _ fun m _ => ((integrable_pow_gauss (d - m)).const_mul (x ^ m)).mul_const _]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [integral_mul_const, integral_const_mul]

/-- For even d the polynomial E (x + G)^d has nonnegative coefficients and leading coefficient 1,
    so it moves at least as much as x^d on the nonnegative reals. -/
lemma Qstar_sub_ge {d : ℕ} (hd : Even d) {x y : ℝ} (hy : 0 ≤ y) (hxy : y ≤ x) :
    x ^ d - y ^ d ≤ Qstar d x - Qstar d y := by
  rw [Qstar_eq, Qstar_eq, ← Finset.sum_sub_distrib]
  have hterm (m : ℕ) (hm : m ∈ range (d + 1)) :
      0 ≤ x ^ m * gmom (d - m) * d.choose m - y ^ m * gmom (d - m) * d.choose m := by
    have := gmom_nonneg_of_even_sub hd (Nat.lt_succ_iff.1 (mem_range.1 hm))
    have h2 : y ^ m ≤ x ^ m := pow_le_pow_left₀ hy hxy m
    have : 0 ≤ gmom (d - m) * d.choose m := mul_nonneg this (Nat.cast_nonneg _)
    nlinarith
  have hd0 : d ∈ range (d + 1) := mem_range.2 (Nat.lt_succ_self d)
  refine le_trans ?_ (Finset.single_le_sum hterm hd0)
  simp [gmom_zero]

lemma Qstar_abs_ge {d : ℕ} (hd : Even d) {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |x ^ d - y ^ d| ≤ |Qstar d x - Qstar d y| := by
  rcases le_total y x with h | h
  · have := Qstar_sub_ge hd hy h
    have h0 : 0 ≤ x ^ d - y ^ d := sub_nonneg.2 (pow_le_pow_left₀ hy h d)
    rw [abs_of_nonneg h0, abs_of_nonneg (h0.trans this)]
    exact this
  · have := Qstar_sub_ge hd hx h
    have h0 : 0 ≤ y ^ d - x ^ d := sub_nonneg.2 (pow_le_pow_left₀ hx h d)
    rw [abs_sub_comm, abs_sub_comm (Qstar d x), abs_of_nonneg h0, abs_of_nonneg (h0.trans this)]
    exact this

end TensorEngine.WidthRegion
