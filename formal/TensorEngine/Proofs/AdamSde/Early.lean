/- The early steps of the shipped rows (`claims/adam_sde.py`, `claims/adam_sde_limit.py`, `claims/adam_sde_variants.py`):
   the weights of step n + 1 are at least β^n/(n + 1), so Λ² = Σ a²/c ≤ (n + 1)/β2^n at step n + 1 for every
   numerator row of unit sum, ≤ 2/β2 at steps 1 and 2. -/
import TensorEngine.Proofs.AdamSde.Tie

namespace TensorEngine.AdamSde

/-- The weights of step n + 1 are at least b^n/(n + 1): 1 − b^(n+1) ≤ (n + 1)(1 − b) (Bernoulli). -/
lemma emaWeight_ge {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {n m : ℕ} (hm : m ≤ n) :
    b ^ n / (n + 1) ≤ Ops.emaWeight b (n + 1) (m + 1) := by
  unfold Ops.emaWeight
  have hδ : 0 < 1 - b := by linarith
  have hbn : 0 < 1 - b ^ (n + 1) := sub_pos.2 (pow_lt_one₀ hb0 hb1 (Nat.succ_ne_zero n))
  have hber := one_add_mul_le_pow (a := -(1 - b)) (by linarith) (n + 1)
  rw [show 1 + -(1 - b) = b by ring] at hber
  push_cast at hber
  rw [show n + 1 - (m + 1) = n - m by omega, div_le_div_iff₀ (by positivity) hbn]
  have hp : b ^ n ≤ b ^ (n - m) := pow_le_pow_of_le_one hb0 hb1.le (Nat.sub_le n m)
  calc b ^ n * (1 - b ^ (n + 1)) ≤ b ^ (n - m) * ((n + 1) * (1 - b)) :=
        mul_le_mul hp (by linarith) hbn.le (pow_nonneg hb0 _)
    _ = (1 - b) * b ^ (n - m) * (n + 1) := by ring

/-- Λ_t² = Σ_k a_k²/c_k ≤ (t + 1)/β2^t at step t + 1 (weights ≥ β2^t/(t + 1)), every β1. -/
lemma lambda_sq_le {b1 b2 : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) {K : ℕ}
    (t : Fin K) : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ((t : ℕ) + 1) / b2 ^ (t : ℕ) := by
  set B : ℝ := ((t : ℕ) + 1) / b2 ^ (t : ℕ)
  calc ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ ∑ k, B * emaRow b1 t k := Finset.sum_le_sum fun k _ => by
        have ha0 := emaRow_nonneg hb10 hb11 t k
        have ha1 : emaRow b1 t k ≤ 1 :=
          (sum_emaRow hb10 hb11 t) ▸ Finset.single_le_sum (fun l _ => emaRow_nonneg hb10 hb11 t l) (Finset.mem_univ k)
        by_cases hk : k ≤ t
        · have hc : b2 ^ (t : ℕ) / ((t : ℕ) + 1) ≤ emaRow b2 t k := by
            simp only [emaRow, hk, ↓reduceIte]
            exact emaWeight_ge hb20.le hb21 (Fin.le_iff_val_le_val.1 hk)
          calc emaRow b1 t k ^ 2 / emaRow b2 t k ≤ emaRow b1 t k ^ 2 / (b2 ^ (t : ℕ) / ((t : ℕ) + 1)) :=
                div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) hc
            _ = B * emaRow b1 t k ^ 2 := by simp only [B]; field_simp
            _ ≤ B * emaRow b1 t k := mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
        · simp [emaRow, hk]
    _ = B := by rw [← Finset.mul_sum, sum_emaRow hb10 hb11 t, mul_one]

/-- Λ_t² ≤ 2/β2 at steps 1 and 2 (t ≤ 1), for every β1. -/
lemma lambda_sq_early {b1 b2 : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 < b2) (hb21 : b2 < 1) {K : ℕ}
    (t : Fin K) (ht : (t : ℕ) ≤ 1) : ∑ k, emaRow b1 t k ^ 2 / emaRow b2 t k ≤ 2 / b2 := by
  refine (lambda_sq_le hb10 hb11 hb20 hb21 t).trans ?_
  rcases Nat.le_one_iff_eq_zero_or_eq_one.1 ht with h | h <;> rw [h]
  · rw [Nat.cast_zero, pow_zero, zero_add, le_div_iff₀ hb20]
    linarith
  · norm_num

end TensorEngine.AdamSde
