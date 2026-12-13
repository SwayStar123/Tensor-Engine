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
  rw [← pow_mul, mul_comm]

/-- Chebyshev for the empirical m-th moment at scale t / √b. -/
lemma emom_tail (hb : 0 < b) (m : ℕ) {t : ℝ} (ht : 0 < t) :
    stdPi b {z | t / √(b : ℝ) ≤ |emom b z m - gmom m|} ≤ ENNReal.ofReal (16 * gmom (2 * m) / t ^ 2) := by
  have hb' : (0 : ℝ) < b := Nat.cast_pos.2 hb
  have hτ : 0 < t / √(b : ℝ) := div_pos ht (Real.sqrt_pos.2 hb')
  have h := TensorEngine.Rate.iid_average_tail_even (gaussianReal 0 1) (fun x : ℝ => x ^ m)
    (s := 1) one_pos (by simpa using memLp_pow_gauss m) hτ hb
  refine h.trans (ENNReal.ofReal_le_ofReal (le_of_eq ?_))
  simp only [mul_one, pow_one, Nat.cast_one]
  rw [show (2 * 1 : ℕ) = 2 from rfl]
  simp only [integral_abs_pow_sq]
  rw [div_pow, Real.sq_sqrt hb'.le]
  field_simp
  norm_num

end TensorEngine.WidthRegion
