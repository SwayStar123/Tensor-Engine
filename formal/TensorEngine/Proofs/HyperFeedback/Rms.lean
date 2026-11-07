/- The stream state's RMS and the feedback expansion's Gram polynomial in it. -/
import TensorEngine.Proofs.HyperFeedback.Expansion

open scoped BigOperators

namespace TensorEngine.HyperFeedback

variable {n d : ℕ}

/-- The state `Fin n → Fin d → ℝ` (sup norm) viewed in its entrywise ℓ² space. -/
def l2State : (Fin n → Fin d → ℝ) →ₗ[ℝ] PiLp 2 (fun _ : Fin n => EuclideanSpace ℝ (Fin d)) where
  toFun X := WithLp.toLp 2 fun k => WithLp.toLp 2 (X k)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- The RMS of a state's `n d` entries. -/
noncomputable def stateRMS (X : Fin n → Fin d → ℝ) : ℝ :=
  Real.sqrt ((∑ k, ∑ r, X k r ^ 2) / (n * d))

theorem norm_l2State_sq (X : Fin n → Fin d → ℝ) : ‖l2State X‖ ^ 2 = ∑ k, ∑ r, X k r ^ 2 := by
  change ‖(WithLp.toLp 2 fun k => WithLp.toLp 2 (X k) : PiLp 2 fun _ : Fin n => EuclideanSpace ℝ (Fin d))‖ ^ 2 = _
  simp [PiLp.norm_sq_eq_of_L2]

theorem stateRMS_eq (X : Fin n → Fin d → ℝ) : stateRMS X = ‖l2State X‖ / Real.sqrt (n * d) := by
  rw [stateRMS, ← norm_l2State_sq, Real.sqrt_div' _ (by positivity), Real.sqrt_sq (norm_nonneg _)]

/-- The squared RMS of the expansion `Σ_k z^k V_k` on the state is `1/(n d)` times the Gram polynomial of its
coefficients. -/
theorem stateRMS_sq_feedbackState (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ))
    (f : ℕ → Fin n → Fin d → ℝ) (x : Fin n → Fin d → ℝ) (L : ℕ) (z : ℝ) :
    stateRMS (feedbackState A B f x L z) ^ 2 =
      (gramPolynomial (fun k => l2State (feedbackCoeff A B f x L k)) L).eval z / (n * d) := by
  rw [stateRMS, Real.sq_sqrt (div_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    sq_nonneg _) (by positivity)), ← norm_l2State_sq, feedbackState_eq_sum, map_sum,
    gramPolynomial_eval]
  simp only [map_smul]

/-- The state's RMS is at most the nonnegative mixture `Σ_k |z|^k RMS(V_k)`. -/
theorem stateRMS_feedbackState_le_mixture (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ))
    (f : ℕ → Fin n → Fin d → ℝ) (x : Fin n → Fin d → ℝ) (L : ℕ) (z : ℝ) :
    stateRMS (feedbackState A B f x L z) ≤
      ∑ k ∈ Finset.range (L + 1), |z| ^ k * stateRMS (feedbackCoeff A B f x L k) := by
  simp only [stateRMS_eq, feedbackState_eq_sum, map_sum, map_smul, mul_div_assoc', ← Finset.sum_div]
  exact div_le_div_of_nonneg_right (norm_sum_le_mixture _ L z) (Real.sqrt_nonneg _)

/-- Coefficients on a common ray make the state's RMS, for `z ≥ 0`, exactly `Σ_k z^k RMS(V_k)`. -/
theorem stateRMS_feedbackState_eq_mixture_of_ray
    (A B : ℕ → (Fin n → Fin d → ℝ) →ₗ[ℝ] (Fin n → Fin d → ℝ)) (f : ℕ → Fin n → Fin d → ℝ)
    (x u : Fin n → Fin d → ℝ) (L : ℕ) (hray : ∀ k, ∃ c : ℝ, 0 ≤ c ∧ feedbackCoeff A B f x L k = c • u)
    {z : ℝ} (hz : 0 ≤ z) :
    stateRMS (feedbackState A B f x L z) =
      ∑ k ∈ Finset.range (L + 1), z ^ k * stateRMS (feedbackCoeff A B f x L k) := by
  have hray' : ∀ k, ∃ c : ℝ, 0 ≤ c ∧ l2State (feedbackCoeff A B f x L k) = c • l2State u := fun k => by
    obtain ⟨c, hc, h⟩ := hray k
    exact ⟨c, hc, by rw [h, map_smul]⟩
  simp only [stateRMS_eq, feedbackState_eq_sum, map_sum, map_smul, mul_div_assoc', ← Finset.sum_div]
  rw [norm_sum_eq_mixture_of_ray _ _ hray' L hz]

end TensorEngine.HyperFeedback
