/- The early steps of the shipped rows (`claims/adam_sde.py`, `claims/adam_sde_limit.py`, `claims/adam_sde_variants.py`):
   the weights of step n + 1 are at least β^n/(n + 1), so those of steps 1 and 2 are at least β2/2 and
   Λ² = Σ a²/c ≤ 2/β2 there for every numerator row of unit sum. -/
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

/-- The β2 weights of steps 1 and 2 are at least β2/2. -/
lemma emaWeight_early {b : ℝ} (hb0 : 0 < b) (hb1 : b < 1) {n m : ℕ} (hn : n ≤ 1) (hm : m ≤ n) :
    b / 2 ≤ Ops.emaWeight b (n + 1) (m + 1) := by
  refine le_trans ?_ (emaWeight_ge hb0.le hb1 hm)
  interval_cases n
  · norm_num
    linarith
  · norm_num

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
