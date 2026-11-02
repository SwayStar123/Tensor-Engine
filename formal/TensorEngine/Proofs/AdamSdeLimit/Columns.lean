/- Column sums of the shipped bias-corrected EMA rows (`claims/adam_sde_limit.py`): a_{t,k} ≤ 1/t + (1 − β) β^(t−k),
   so W_k = Σ_t a_{t,k} ≤ 1 + H_k with H_k = Σ_{t ≥ k} 1/t, and Σ_k H_k² ≤ 2K gives Σ_k W_k² ≤ 6K for every β. -/
import TensorEngine.Proofs.AdamSde.Tie

open Finset

namespace TensorEngine.AdamSdeLimit

open AdamSde

/-- β^t (1 + t (1 − β)) ≤ 1 (Bernoulli: (2 − β)^t ≥ 1 + t (1 − β), and β (2 − β) ≤ 1). -/
lemma pow_mul_one_add_le {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (t : ℕ) : b ^ t * (1 + t * (1 - b)) ≤ 1 := by
  have h1 : 1 + t * (1 - b) ≤ (2 - b) ^ t := by
    have := one_add_mul_le_pow (a := 1 - b) (by linarith) t
    rwa [show 1 + (1 - b) = 2 - b by ring] at this
  calc b ^ t * (1 + t * (1 - b)) ≤ b ^ t * (2 - b) ^ t := mul_le_mul_of_nonneg_left h1 (pow_nonneg hb0 _)
    _ = (b * (2 - b)) ^ t := (mul_pow _ _ _).symm
    _ ≤ 1 := pow_le_one₀ (by nlinarith) (by nlinarith)

/-- The bias-corrected weight is at most 1/t plus the uncorrected one. -/
lemma emaWeight_le {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {t : ℕ} (ht : 1 ≤ t) (k : ℕ) :
    Ops.emaWeight b t k ≤ 1 / t + (1 - b) * b ^ (t - k) := by
  unfold Ops.emaWeight
  have hbt : b ^ t < 1 := pow_lt_one₀ hb0 hb1 (by omega)
  have htpos : (0 : ℝ) < t := by exact_mod_cast ht
  have key := pow_mul_one_add_le hb0 hb1 t
  have hp : 0 ≤ b ^ (t - k) := pow_nonneg hb0 _
  have hp1 : b ^ (t - k) ≤ 1 := pow_le_one₀ hb0 hb1.le
  have hbt0 : 0 ≤ b ^ t := pow_nonneg hb0 _
  have h1 : (1 - b) * b ^ t ≤ (1 - b ^ t) / t := by
    rw [le_div_iff₀ htpos]
    nlinarith
  have h2 : (1 - b) * b ^ (t - k) * b ^ t ≤ (1 - b) * b ^ t := by
    have : 0 ≤ (1 - b) * b ^ t := mul_nonneg (by linarith) hbt0
    nlinarith
  rw [div_le_iff₀ (by linarith)]
  have h3 : 1 / (t : ℝ) * (1 - b ^ t) = (1 - b ^ t) / t := by ring
  nlinarith

/-- H(K, k) = Σ_{k ≤ t < K} 1/(t + 1). -/
noncomputable def hsum (K k : ℕ) : ℝ := ∑ t ∈ range K, if k ≤ t then 1 / ((t : ℝ) + 1) else 0

/-- G(K, k) = Σ_{k ≤ t < K} β^(t − k). -/
noncomputable def gsum (b : ℝ) (K k : ℕ) : ℝ := ∑ t ∈ range K, if k ≤ t then b ^ (t - k) else 0

lemma gsum_mul (b : ℝ) (K k : ℕ) : (1 - b) * gsum b K k = if k ≤ K then 1 - b ^ (K - k) else 0 := by
  induction K with
  | zero =>
    simp only [gsum, range_zero, sum_empty, mul_zero]
    split_ifs with h
    · simp [Nat.le_zero.1 h]
    · rfl
  | succ K ih =>
    rw [gsum, sum_range_succ, ← gsum, mul_add, ih]
    by_cases h : k ≤ K
    · rw [ite_eq_left h, ite_eq_left h, ite_eq_left (by omega), show K + 1 - k = K - k + 1 by omega, pow_succ]
      ring
    · rw [ite_eq_right h, ite_eq_right h]
      by_cases h' : k = K + 1
      · simp [h']
      · rw [ite_eq_right (by omega)]
        simp

lemma gsum_le {b : ℝ} (hb0 : 0 ≤ b) (K k : ℕ) : (1 - b) * gsum b K k ≤ 1 := by
  rw [gsum_mul]
  split_ifs
  · linarith [pow_nonneg hb0 (K - k)]
  · norm_num

lemma hsum_succ (K k : ℕ) (hk : k ≤ K) : hsum (K + 1) k = hsum K k + 1 / ((K : ℝ) + 1) := by
  rw [hsum, sum_range_succ, ite_eq_left hk, ← hsum]

lemma hsum_self (K : ℕ) : hsum K K = 0 :=
  sum_eq_zero fun t ht => ite_eq_right (by simp only [mem_range] at ht; omega)

lemma hsum_nonneg (K k : ℕ) : 0 ≤ hsum K k :=
  sum_nonneg fun t _ => by split_ifs <;> positivity

/-- Σ_k H(K, k) = K: each t < K is counted t + 1 times with weight 1/(t + 1). -/
lemma sum_hsum (K : ℕ) : ∑ k ∈ range K, hsum K k = K := by
  induction K with
  | zero => simp
  | succ K ih =>
    have hK : ((K : ℝ) + 1) ≠ 0 := by positivity
    rw [sum_congr rfl fun k hk => hsum_succ K k (by simp only [mem_range] at hk; omega), sum_add_distrib,
      sum_range_succ, ih, hsum_self, sum_const, card_range, nsmul_eq_mul]
    push_cast
    field_simp
    ring

/-- Σ_k H(K, k)² ≤ 2K (exactly 2K − H(K, 0)). -/
lemma sum_hsum_sq (K : ℕ) : ∑ k ∈ range K, hsum K k ^ 2 ≤ 2 * K := by
  induction K with
  | zero => simp
  | succ K ih =>
    have hK : (0 : ℝ) < (K : ℝ) + 1 := by positivity
    have hs : ∑ k ∈ range (K + 1), hsum K k = K := by rw [sum_range_succ, sum_hsum, hsum_self, add_zero]
    have hq : ∑ k ∈ range (K + 1), hsum K k ^ 2 = ∑ k ∈ range K, hsum K k ^ 2 := by
      rw [sum_range_succ, hsum_self]
      ring
    rw [sum_congr rfl fun k hk => by rw [hsum_succ K k (by simp only [mem_range] at hk; omega)]]
    have : ∑ k ∈ range (K + 1), (hsum K k + 1 / ((K : ℝ) + 1)) ^ 2 =
        ∑ k ∈ range (K + 1), hsum K k ^ 2 + 2 / ((K : ℝ) + 1) * ∑ k ∈ range (K + 1), hsum K k +
          ((K : ℝ) + 1) * (1 / ((K : ℝ) + 1)) ^ 2 := by
      simp only [add_sq, sum_add_distrib, mul_sum, sum_const, card_range, nsmul_eq_mul]
      push_cast
      congr 1
      refine congrArg₂ _ rfl (sum_congr rfl fun k _ => by ring)
    rw [this, hs, hq]
    push_cast
    have h1 : 2 / ((K : ℝ) + 1) * K + ((K : ℝ) + 1) * (1 / ((K : ℝ) + 1)) ^ 2 ≤ 2 := by
      rw [div_mul_eq_mul_div, one_div, inv_pow, ← div_eq_mul_inv, sq, ← div_div, div_self hK.ne', ← add_div,
        div_le_iff₀ hK]
      linarith
    linarith

/-- Column k of the shipped rows on a window of K steps: W_k ≤ 1 + H(K, k). -/
lemma colW_le {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) {K : ℕ} (k : Fin K) :
    ∑ t, emaRow b t k ≤ 1 + hsum K k := by
  have hrow : ∑ t, emaRow b t k =
      ∑ t ∈ range K, if (k : ℕ) ≤ t then Ops.emaWeight b (t + 1) ((k : ℕ) + 1) else 0 := by
    rw [← Fin.sum_univ_eq_sum_range (fun t => if (k : ℕ) ≤ t then Ops.emaWeight b (t + 1) ((k : ℕ) + 1) else 0)]
    simp only [emaRow, Fin.le_iff_val_le_val]
  have hterm : ∀ t ∈ range K, (if (k : ℕ) ≤ t then Ops.emaWeight b (t + 1) ((k : ℕ) + 1) else 0) ≤
      (if (k : ℕ) ≤ t then 1 / ((t : ℝ) + 1) else 0) + (1 - b) * (if (k : ℕ) ≤ t then b ^ (t - k) else 0) :=
    fun t _ => by
      split_ifs
      · have := emaWeight_le hb0 hb1 (t := t + 1) (by omega) ((k : ℕ) + 1)
        rwa [show t + 1 - ((k : ℕ) + 1) = t - k by omega, Nat.cast_succ] at this
      · simp
  rw [hrow]
  refine (sum_le_sum hterm).trans ?_
  rw [sum_add_distrib, ← mul_sum, ← hsum, ← gsum]
  linarith [gsum_le hb0 K k]

/-- K ≤ Σ_k W_k² ≤ 6K for the shipped rows, every β ∈ [0, 1). -/
lemma sum_colW_sq {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (K : ℕ) :
    ∑ k : Fin K, (∑ t, emaRow b t k) ^ 2 ≤ 6 * K := by
  have h1 : ∀ k : Fin K, (∑ t, emaRow b t k) ^ 2 ≤ 2 + 2 * hsum K k ^ 2 := fun k => by
    have hW : 0 ≤ ∑ t, emaRow b t k := sum_nonneg fun t _ => emaRow_nonneg hb0 hb1 t k
    have := pow_le_pow_left₀ hW (colW_le hb0 hb1 k) 2
    nlinarith [sq_nonneg (hsum K k - 1)]
  refine (sum_le_sum fun k _ => h1 k).trans ?_
  rw [sum_add_distrib, ← mul_sum, Fin.sum_univ_eq_sum_range (fun k => hsum K k ^ 2)]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  linarith [sum_hsum_sq K]

end TensorEngine.AdamSdeLimit
