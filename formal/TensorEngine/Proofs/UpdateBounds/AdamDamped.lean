/- The executed damped Adam update (`Ops.adamUpdate`, ratio form `Ops.adamUpdate_eq`) is at most its first moment over
   eps: |u_t| ≤ Σ_k a_k |g_{k+1}| / eps with the nonnegative weights a = `Ops.emaWeights b1 t`, hence at most the
   history max of |g| over eps (the weights sum to one, `Ops.sum_emaWeights`). -/
import TensorEngine.OpsReal.Updates

namespace TensorEngine.UpdateBounds

/-- (1 - b) b^(t-1-k) / (1 - b^t) ≥ 0 for b ≥ 0: numerator and denominator share their sign (both 0 at b = 1). -/
theorem emaWeights_nonneg {b : ℝ} (hb : 0 ≤ b) {t : ℕ} (k : Fin t) : 0 ≤ Ops.emaWeights b t k := by
  sorry

/-- |u_t| ≤ (Σ_k a_k |g_{k+1}|) / eps: the denominator is at least eps, the numerator at most the weighted |g|. -/
theorem abs_adamUpdate_le_damped {b1 : ℝ} (b2 : ℝ) {eps : ℝ} (hb1 : 0 ≤ b1) (heps : 0 < eps) (g : ℕ → ℝ)
    (t : ℕ) :
    |Ops.adamUpdate b1 b2 eps g t| ≤ (∑ k : Fin t, Ops.emaWeights b1 t k * |g (k + 1)|) / eps := by
  sorry

/-- |u_t| ≤ M / eps when |g_l| ≤ M at every step l ≤ t (t ≥ 1, 0 ≤ b1 < 1). -/
theorem abs_adamUpdate_le_history {b1 : ℝ} (b2 : ℝ) {eps M : ℝ} (hb0 : 0 ≤ b1) (hb1 : b1 < 1) (heps : 0 < eps)
    (g : ℕ → ℝ) {t : ℕ} (ht : 1 ≤ t) (hM : ∀ l, 1 ≤ l → l ≤ t → |g l| ≤ M) :
    |Ops.adamUpdate b1 b2 eps g t| ≤ M / eps := by
  sorry

end TensorEngine.UpdateBounds
