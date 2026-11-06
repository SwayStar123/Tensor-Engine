/- Proofs of the HyperFeedback claims (`tensor_engine/claims/hyper_feedback.py`): the identity of each claim is the
   tuple of the theorems in `Proofs/HyperFeedback/` it states; the witnesses instantiate those theorems' hypotheses. -/
import TensorEngine.Generated.HyperFeedback
import TensorEngine.Proofs.HyperFeedback.Expansion
import TensorEngine.Proofs.HyperFeedback.Secant
import TensorEngine.Proofs.HyperFeedback.Executed
import TensorEngine.Proofs.HyperFeedback.Truncation

namespace TensorEngine

namespace HyperFeedback

/-- Equal constant polynomials on `(0, 1)` satisfy the hypotheses of the coefficient-uniqueness theorem. -/
theorem curve_coeffs_hypotheses_witness :
    ∃ (N : ℕ) (h h' : ℕ → ℝ) (lo hi : ℝ), lo < hi ∧
      ∀ z ∈ Set.Ioo lo hi,
        ∑ s ∈ Finset.range (N + 1), h s * z ^ s = ∑ s ∈ Finset.range (N + 1), h' s * z ^ s :=
  ⟨1, fun _ => 1, fun _ => 1, 0, 1, by norm_num, fun _ _ => rfl⟩

/-- The triple `(1, 1, 1)` satisfies the hypotheses of the Gram-realisation theorem. -/
theorem quadratic_gram_hypotheses_witness :
    ∃ A B C : ℝ, 0 < A ∧ 0 ≤ B ∧ C ^ 2 ≤ A * B :=
  ⟨1, 1, 1, one_pos, zero_le_one, by norm_num⟩

/-- Constant mixing, write and branch (with zero derivatives) satisfy the hypotheses of the block's
derivative and secant theorems. -/
theorem hyperUpdate_hypotheses_witness (n d : ℕ) :
    ∃ (M : (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ) (c : (Fin n → Fin d → ℝ) → Fin n → ℝ)
      (β : (Fin n → Fin d → ℝ) → Fin d → ℝ)
      (M' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin n → ℝ))
      (c' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → ℝ))
      (β' : (Fin n → Fin d → ℝ) → (Fin n → Fin d → ℝ) →L[ℝ] (Fin d → ℝ)),
      (∀ X, HasFDerivAt M (M' X) X) ∧ (∀ X, HasFDerivAt c (c' X) X) ∧ (∀ X, HasFDerivAt β (β' X) X) ∧
        ContDiff ℝ 1 M ∧ ContDiff ℝ 1 c ∧ ContDiff ℝ 1 β :=
  ⟨fun _ _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0, fun _ => 0,
    fun X => hasFDerivAt_const _ X, fun X => hasFDerivAt_const _ X, fun X => hasFDerivAt_const _ X,
    contDiff_const, contDiff_const, contDiff_const⟩

/-- The constant stack `1` against `0`, identity transport and zero feedback satisfy the stack hypotheses. -/
theorem stack_difference_hypotheses_witness :
    ∃ (Xplus Xminus : ℕ → ℝ) (A B : ℕ → ℝ →ₗ[ℝ] ℝ) (f : ℕ → ℝ),
      ∀ l, Xplus (l + 1) - Xminus (l + 1) = (A l + B l) (Xplus l - Xminus l) + f l :=
  ⟨fun _ => 1, fun _ => 0, fun _ => LinearMap.id, fun _ => 0, fun _ => 0, fun _ => by simp⟩

/-- The identity transport with zero feedback satisfies the operator-bound hypotheses of the truncation
theorems. -/
theorem truncation_hypotheses_witness :
    ∃ (A B : ℕ → ℝ →L[ℝ] ℝ) (a b : ℕ → ℝ),
      (∀ l, 1 ≤ a l) ∧ (∀ l, ‖A l‖ ≤ a l) ∧ (∀ l, ‖B l‖ ≤ b l) ∧ (∀ l, 0 ≤ b l) :=
  ⟨fun _ => ContinuousLinearMap.id ℝ ℝ, fun _ => 0, fun _ => 1, fun _ => 0, fun _ => le_rfl,
    fun _ => ContinuousLinearMap.norm_id_le, fun _ => by simp, fun _ => le_rfl⟩

end HyperFeedback

theorem hyper_feedback_expansion_identity_holds : hyper_feedback_expansion_identity :=
  ⟨HyperFeedback.feedbackState_eq_sum, HyperFeedback.feedbackCoeff_eq_zero_of_lt, HyperFeedback.norm_sum_sq,
    HyperFeedback.gram_nonnegative, HyperFeedback.curve_coeffs_unique, HyperFeedback.norm_add_smul_sq,
    HyperFeedback.quadratic_gram_realized⟩

theorem hyper_feedback_secant_identity_holds : hyper_feedback_secant_identity :=
  ⟨HyperFeedback.hyperUpdate_line_deriv, HyperFeedback.hyperUpdate_secant,
    HyperFeedback.stack_difference_recurrence, HyperFeedback.stack_difference_eq_coeff_sum⟩

theorem hyper_feedback_truncation_identity_holds : hyper_feedback_truncation_identity :=
  ⟨HyperFeedback.feedbackCoeff_norm_le, HyperFeedback.feedback_truncation_le,
    HyperFeedback.feedback_truncation_uniform⟩

end TensorEngine
