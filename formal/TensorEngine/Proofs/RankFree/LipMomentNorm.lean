import TensorEngine.Proofs.RankFree.LipVector

open Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {n r : ℕ}

abbrev momentNorm (r : ℕ) (x : Row n) : ℝ :=
  ‖(WithLp.toLp (2 * r : ℕ) x : PiLp (2 * r : ℕ) (fun _ : Fin n => ℝ))‖

lemma momentNorm_nonneg (r : ℕ) (x : Row n) : 0 ≤ momentNorm r x := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · have hz (q : ℝ≥0∞) (hq : q = 0) :
        0 ≤ ‖(WithLp.toLp q x : PiLp q (fun _ : Fin n => ℝ))‖ := by
      subst q
      rw [PiLp.norm_eq_card]
      positivity
    exact hz (↑(2 * 0 : ℕ) : ℝ≥0∞) (by norm_num)
  · letI : Fact (1 ≤ (↑(2 * r : ℕ) : ℝ≥0∞)) := ⟨by exact_mod_cast (show 1 ≤ 2 * r by omega)⟩
    exact norm_nonneg (WithLp.toLp (2 * r : ℕ) x : PiLp (2 * r : ℕ) (fun _ : Fin n => ℝ))

lemma momentNorm_pow (hr : 0 < r) (x : Row n) :
    momentNorm r x ^ (2 * r) = ∑ i, |x i| ^ (2 * r) := by
  have ht : (0 : ℝ) < (2 * r : ℕ) := by exact_mod_cast (show 0 < 2 * r by omega)
  have hq : (0 : ℝ) < ((↑(2 * r : ℕ) : ℝ≥0∞)).toReal := by simpa only [ENNReal.toReal_natCast] using ht
  rw [momentNorm, PiLp.norm_eq_sum hq]
  simp only [ENNReal.toReal_natCast, PiLp.toLp_apply, Real.norm_eq_abs, Real.rpow_natCast, one_div]
  exact Real.rpow_inv_natCast_pow (sum_nonneg fun _ _ => by positivity) (by omega)

lemma momentNorm_le_euclid (hr : 0 < r) (x : Row n) : momentNorm r x ≤ euclid x := by
  apply le_of_pow_le_pow_left₀ (by omega : 2 * r ≠ 0) (Real.sqrt_nonneg _)
  rw [momentNorm_pow hr, show 2 * r = 2 + 2 * (r - 1) by omega, pow_add, pow_mul]
  let b := euclid x ^ 2
  have h0 : 0 ≤ b := sq_nonneg _
  have hb : b = ∑ i, (x i) ^ 2 := Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
  have hterm (i : Fin n) : |x i| ^ (2 + 2 * (r - 1)) ≤ (x i) ^ 2 * b ^ (r - 1) := by
    rw [pow_add, pow_mul, sq_abs]
    refine mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (sq_nonneg _) ?_ _) (sq_nonneg _)
    rw [hb]
    exact single_le_sum (fun j _ => sq_nonneg (x j)) (mem_univ i)
  calc
    _ ≤ ∑ i, (x i) ^ 2 * b ^ (r - 1) := sum_le_sum fun i _ => hterm i
    _ = _ := by
      change (∑ i, (x i) ^ 2 * b ^ (r - 1)) = b * b ^ (r - 1)
      rw [← sum_mul, ← hb]

lemma abs_momentNorm_sub_le (hr : 0 < r) (x y : Row n) :
    |momentNorm r x - momentNorm r y| ≤ euclid (x - y) := by
  letI : Fact (1 ≤ (↑(2 * r : ℕ) : ℝ≥0∞)) := ⟨by exact_mod_cast (show 1 ≤ 2 * r by omega)⟩
  refine (abs_norm_sub_norm_le (WithLp.toLp (2 * r : ℕ) x : PiLp (2 * r : ℕ) (fun _ : Fin n => ℝ))
    (WithLp.toLp (2 * r : ℕ) y)).trans ?_
  rw [← WithLp.toLp_sub]
  exact momentNorm_le_euclid hr (x - y)

end TensorEngine.Programs.RankFree
