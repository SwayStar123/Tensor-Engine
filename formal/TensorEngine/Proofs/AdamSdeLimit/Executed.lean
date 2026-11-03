/- The horizon increment of the executed Adam step (`claims/adam_sde_limit.py`): K updates `Ops.adamUpdate` at
   gradients f + s ξ_j with f/s = φ/√K, eps = e s, are the increment S(φ/√K) of `Increment.lean` on the shipped rows
   (`adam_sde_executed_tie`), whose column sums give K ≤ Σ W² ≤ 6K. -/
import TensorEngine.Proofs.AdamSde
import TensorEngine.Proofs.AdamSdeLimit.Increment

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

/-- K ≤ Σ_k W_k² ≤ 6K for the shipped rows (`adam_sde_var_m_lower`, `sum_colW_sq`). -/
lemma colW_sq_bounds {b : ℝ} (hb0 : 0 ≤ b) (hb1 : b < 1) (K : ℕ) :
    (K : ℝ) ≤ ∑ k : Fin K, (∑ t, emaRow b t k) ^ 2 ∧ ∑ k : Fin K, (∑ t, emaRow b t k) ^ 2 ≤ 6 * K := by
  refine ⟨?_, sum_colW_sq hb0 hb1 K⟩
  have h := (adam_sde_var_m_lower_identity_holds K K (fun t k => emaRow b t k) (sum_emaRow hb0 hb1)).2
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp
  · exact le_of_mul_le_mul_left (by rwa [← sq]) (by exact_mod_cast hK : (0 : ℝ) < K)

/-- K · (φ/√K) = φ √K. -/
lemma nat_mul_div_sqrt (K : ℕ) (φ : ℝ) : (K : ℝ) * (φ / Real.sqrt K) = φ * Real.sqrt K := by
  calc (K : ℝ) * (φ / Real.sqrt K) = φ * (K / Real.sqrt K) := by ring
    _ = φ * Real.sqrt K := by rw [Real.div_sqrt]

/-- K · (φ/√K)² ≤ φ². -/
lemma nat_mul_div_sqrt_sq (K : ℕ) (φ : ℝ) : (K : ℝ) * (φ / Real.sqrt K) ^ 2 ≤ φ ^ 2 := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · simp [sq_nonneg]
  · have hKr : (0 : ℝ) < K := by exact_mod_cast hK
    rw [div_pow, Real.sq_sqrt hKr.le, mul_div_cancel₀ _ hKr.ne']

/-- The K executed updates at gradients f + s ξ_j with f/s = φ/√K, eps = e s are the increment S(φ/√K). -/
lemma executed_eq_incr {b1 b2 e φ s : ℝ} (hb10 : 0 ≤ b1) (hb11 : b1 < 1) (hb20 : 0 ≤ b2) (hb21 : b2 < 1)
    (hs : 0 < s) (K : ℕ) (ξ : ℕ → ℝ) :
    ∑ t : Fin K, Ops.adamUpdate b1 b2 (e * s) (fun j => φ * s / Real.sqrt K + s * ξ j) ((t : ℕ) + 1) =
      incr (emaRow b1) (emaRow b2) e (φ / Real.sqrt K) (fun k : Fin K => ξ ((k : ℕ) + 1)) := by
  refine Finset.sum_congr rfl fun t _ => ?_
  have h := (adam_sde_executed_tie_identity_holds K b1 b2 (φ * s / Real.sqrt K) s e ξ hb10 hb11 hb20 hb21 hs).2.2.2.2.2 t
  rw [h, div_right_comm, mul_div_cancel_right₀ _ hs.ne']
  rfl

end TensorEngine.AdamSdeLimit
