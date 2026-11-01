/- The first two steps of the shipped rows (`claims/adam_sde_limit.py`, `claims/adam_sde_variants.py`): the β2 weights
   of steps 1 and 2 are at least β2/2, so Λ² = Σ a²/c ≤ 2/β2 for every numerator row of unit sum. -/
import TensorEngine.Proofs.AdamSde.Tie

namespace TensorEngine.AdamSde

/-- The β2 weights of steps 1 and 2 are at least β2/2. -/
lemma emaWeight_early {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {n m : ℕ} (hn : n ≤ 1) (hm : m ≤ n) :
    b / 2 ≤ Ops.emaWeight b (n + 1) (m + 1) := by
  unfold Ops.emaWeight
  interval_cases n <;> interval_cases m
  · rw [show (0 : ℕ) + 1 - (0 + 1) = 0 by rfl, pow_zero, mul_one, zero_add, pow_one, div_self (by linarith)]
    linarith
  · show b / 2 ≤ (1 - b) * b ^ 1 / (1 - b ^ 2)
    rw [pow_one, le_div_iff₀ (by nlinarith)]
    nlinarith [mul_pos (mul_pos hb0 (sub_pos.2 hb1)) (sub_pos.2 hb1)]
  · show b / 2 ≤ (1 - b) * b ^ 0 / (1 - b ^ 2)
    rw [pow_zero, mul_one, le_div_iff₀ (by nlinarith)]
    have := mul_le_mul_of_nonneg_left (show b * (1 + b) / 2 ≤ 1 by nlinarith) (sub_pos.2 hb1).le
    nlinarith

/-- Λ_t² = Σ_k a_k²/c_k ≤ 2/β2 at steps 1 and 2 (t ≤ 1), for every β1. -/
lemma lambda_sq_early {b1 b2 : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) {K : ℕ}
    (t : Fin K) (ht : (t : ℕ) ≤ 1) : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ 2 / b2 := by
  calc ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ∑ k, 2 / b2 * emaRow b1 t k := Finset.sum_le_sum fun k _ => by
        have ha0 := emaRow_nonneg hb10 hb11 t k
        have ha1 : emaRow b1 t k ≤ 1 :=
          (sum_emaRow hb10 hb11 t) ▸ Finset.single_le_sum (fun l _ => emaRow_nonneg hb10 hb11 t l) (Finset.mem_univ k)
        by_cases hk : k ≤ t
        · have hc : b2 / 2 ≤ emaRow b2 t k := by
            simp only [emaRow, ite_eq_left hk]
            exact emaWeight_early hb20 hb21 ht (Fin.le_iff_val_le_val.1 hk)
          calc emaRow b1 t k ^ 2 / emaRow b2 t k ≤ emaRow b1 t k ^ 2 / (b2 / 2) :=
                div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
            _ ≤ 2 / b2 * emaRow b1 t k := by
                have h2 : 2 / b2 * emaRow b1 t k * b2 = 2 * emaRow b1 t k := by field_simp
                rw [div_div_eq_mul_div, div_le_iff₀ hb20, h2]
                nlinarith
        · simp [emaRow, hk]
    _ = 2 / b2 := by rw [← Finset.mul_sum, sum_emaRow hb10 hb11 t, mul_one]

end TensorEngine.AdamSde
