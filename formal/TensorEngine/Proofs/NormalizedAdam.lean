import TensorEngine.Generated.NormalizedAdam

open Matrix

namespace TensorEngine

theorem normalized_adam_rates_identity_holds : normalized_adam_rates_identity := by
  unfold normalized_adam_rates_identity
  norm_num

theorem skew_orthogonal_isometry_identity_holds : skew_orthogonal_isometry_identity := by
  intro n _ _ R s ρ hρ hskew hortho hrho
  have hRR : (-R) * R = 1 := by rw [← hskew, hortho]
  rw [Matrix.transpose_smul, Matrix.transpose_add, Matrix.transpose_smul, Matrix.transpose_smul,
    Matrix.transpose_one, hskew]
  rw [Matrix.mul_smul, Matrix.smul_mul, smul_smul]
  rw [add_mul, mul_add, mul_add]
  simp only [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, Matrix.mul_one, smul_smul]
  rw [hRR]
  ext i j
  simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul, Matrix.neg_apply]
  by_cases hij : i = j
  · subst j
    simp
    field_simp
    nlinarith [hrho]
  · simp [hij, hρ]
    ring

theorem adam_first_direction_bound_identity_holds : adam_first_direction_bound_identity := by
  intro g ε hε
  rw [abs_div]
  have hden : 0 ≤ |g| + ε := add_nonneg (abs_nonneg _) hε
  rw [abs_of_nonneg hden]
  by_cases hz : |g| + ε = 0
  · simp [hz]
  · exact (div_le_one (lt_of_le_of_ne hden (Ne.symm hz))).2 (le_add_of_nonneg_right hε)

theorem normalized_stream_telescoping_identity_holds : normalized_stream_telescoping_identity := by
  intro n _ _ L lam Q h0 h1 hL base init iso step
  have bound : ∀ l ≤ L, ‖h1 l - h0 l‖ ≤ (l : ℝ) * (8 * lam / L) := by
    intro l hl
    induction l with
    | zero => simp [base]
    | succ l ih =>
      have hlt : l < L := Nat.lt_of_succ_le hl
      rw [init l hlt]
      calc
        ‖h1 (l + 1) - Q l *ᵥ h0 l‖ ≤
            ‖h1 (l + 1) - Q l *ᵥ h1 l‖ + ‖Q l *ᵥ h1 l - Q l *ᵥ h0 l‖ := by
              rw [show h1 (l + 1) - Q l *ᵥ h0 l =
                (h1 (l + 1) - Q l *ᵥ h1 l) + (Q l *ᵥ h1 l - Q l *ᵥ h0 l) by abel]
              exact norm_add_le _ _
        _ ≤ 8 * lam / L + ‖h1 l - h0 l‖ := by
          rw [← Matrix.mulVec_sub, iso]
          simpa [add_comm] using add_le_add_right (step l hlt) ‖h1 l - h0 l‖
        _ ≤ ((l + 1 : ℕ) : ℝ) * (8 * lam / L) := by
          rw [Nat.cast_add, Nat.cast_one]
          linarith [ih (Nat.le_of_lt hlt)]
  convert bound L le_rfl using 1
  field_simp

theorem normalized_block_execution_identity_holds : normalized_block_execution_identity := by
  intro n c a h W
  rfl

end TensorEngine
