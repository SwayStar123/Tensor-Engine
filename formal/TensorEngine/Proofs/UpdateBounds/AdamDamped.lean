/- The executed damped Adam update (`Ops.adamUpdate`, ratio form `Ops.adamUpdate_eq`) is at most its first moment over
   eps: |u_t| ≤ Σ_k a_k |g_{k+1}| / eps with the nonnegative weights a = `Ops.emaWeights b1 t`, hence at most the
   history max of |g| over eps (the weights sum to one, `Ops.sum_emaWeights`). -/
import TensorEngine.OpsReal.Updates

namespace TensorEngine.UpdateBounds

/-- (1 - b) b^(t-1-k) / (1 - b^t) ≥ 0 for b ≥ 0: numerator and denominator share their sign (both 0 at b = 1). -/
theorem adamWeights_nonneg {b : ℝ} (hb : 0 ≤ b) {t : ℕ} (k : Fin t) : 0 ≤ Ops.emaWeights b t k := by
  unfold Ops.emaWeights Ops.emaWeight
  have hpow_k : 0 ≤ b ^ (t - ((k : ℕ) + 1)) := pow_nonneg hb _
  cases le_total b 1 with
  | inl h =>
    have hnum : 0 ≤ (1 - b) * b ^ (t - ((k : ℕ) + 1)) := mul_nonneg (sub_nonneg.2 h) hpow_k
    have hbt : b ^ t ≤ 1 := pow_le_one₀ hb h
    have hden : 0 ≤ 1 - b ^ t := sub_nonneg.2 hbt
    exact div_nonneg hnum hden
  | inr h =>
    have hnum : (1 - b) * b ^ (t - ((k : ℕ) + 1)) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.2 h) hpow_k
    have hbt : 1 ≤ b ^ t := one_le_pow₀ h
    have hden : 1 - b ^ t ≤ 0 := sub_nonpos.2 hbt
    exact div_nonneg_of_nonpos hnum hden

/-- |u_t| ≤ (Σ_k a_k |g_{k+1}|) / eps: the denominator is at least eps, the numerator at most the weighted |g|. -/
theorem abs_adamUpdate_le_damped {b1 : ℝ} (b2 : ℝ) {eps : ℝ} (hb1 : 0 ≤ b1) (heps : 0 < eps) (g : ℕ → ℝ)
    (t : ℕ) :
    |Ops.adamUpdate b1 b2 eps g t| ≤ (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) / eps := by
  rw [Ops.adamUpdate_eq]
  have hnum1 :
      |∑ k : Fin t, Ops.emaWeights b1 t k * g (k + 1)| ≤
        ∑ k : Fin t, |Ops.emaWeights b1 t k * g (k + 1)| :=
    Finset.abs_sum_le_sum_abs _ _
  have hnum2 :
      ∑ k : Fin t, |Ops.emaWeights b1 t k * g (k + 1)| =
        ∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)| := by
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [abs_mul, abs_of_nonneg (adamWeights_nonneg hb1 k)]
  have hnum :
      |∑ k : Fin t, Ops.emaWeights b1 t k * g (k + 1)| ≤
        ∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)| :=
    hnum1.trans_eq hnum2
  have hB : 0 ≤ ∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)| := le_trans (abs_nonneg _) hnum
  have hden : eps ≤ Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + eps :=
    le_add_of_nonneg_left (Real.sqrt_nonneg _)
  have hden_pos : 0 < Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + eps :=
    heps.trans_le hden
  rw [abs_div, abs_of_pos hden_pos]
  have h1 :
      |∑ k : Fin t, Ops.emaWeights b1 t k * g (k + 1)| /
          (Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + eps) ≤
        (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) /
          (Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + eps) :=
    div_le_div_of_nonneg_right hnum hden_pos.le
  have h2 :
      (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) /
          (Real.sqrt (∑ k : Fin t, Ops.emaWeights b2 t k * g (k + 1) ^ 2) + eps) ≤
        (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) / eps :=
    div_le_div_of_nonneg_left hB heps hden
  exact h1.trans h2

/-- |u_t| ≤ M / eps when |g_l| ≤ M at every step l ≤ t (t ≥ 1, 0 ≤ b1 < 1). -/
theorem abs_adamUpdate_le_history {b1 : ℝ} (b2 : ℝ) {eps M : ℝ} (hb0 : 0 ≤ b1) (hb1 : b1 < 1) (heps : 0 < eps)
    (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) (hM : ∀ l, 1 ≤ l → l ≤ t → |g l| ≤ M) :
    |Ops.adamUpdate b1 b2 eps g t| ≤ M / eps := by
  have hsum1 :
      ∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)| ≤
        ∑ k : Fin t, Ops.emaWeights b1 t k * M := by
    refine Finset.sum_le_sum fun k _ => ?_
    have hk1 : 1 ≤ (k : ℕ) + 1 := Nat.le_add_left 1 (k : ℕ)
    have hkt : (k : ℕ) + 1 ≤ t := Nat.succ_le_of_lt k.isLt
    exact mul_le_mul_of_nonneg_left (hM ((k : ℕ) + 1) hk1 hkt) (adamWeights_nonneg hb0 k)
  have hsum2 : ∑ k : Fin t, Ops.emaWeights b1 t k * M = M := by
    rw [← Finset.sum_mul, Ops.sum_emaWeights hb0 hb1 ht, one_mul]
  have hsum : ∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)| ≤ M :=
    hsum1.trans_eq hsum2
  exact (abs_adamUpdate_le_damped b2 hb0 heps g t).trans (div_le_div_of_nonneg_right hsum heps.le)

end TensorEngine.UpdateBounds
