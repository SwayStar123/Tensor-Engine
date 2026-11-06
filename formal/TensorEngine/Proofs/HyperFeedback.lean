/- Proofs of the HyperFeedback claims (`tensor_engine/claims/hyper_feedback.py`): the identity of each claim is the
   tuple of the theorems in `Proofs/HyperFeedback/` it states; the witnesses instantiate those theorems' hypotheses. -/
import Mathlib.Analysis.Calculus.ContDiff.Operations
import TensorEngine.Generated.HyperFeedback
import TensorEngine.Proofs.HyperFeedback.Expansion
import TensorEngine.Proofs.HyperFeedback.Secant
import TensorEngine.Proofs.HyperFeedback.Executed
import TensorEngine.Proofs.HyperFeedback.Truncation

namespace TensorEngine

namespace HyperFeedback

/-- A strictly interior Gram triple satisfies the realisation hypotheses. -/
theorem quadratic_gram_hypotheses_witness :
    ∃ A B C : ℝ, 0 < A ∧ C ^ 2 < A * B :=
  ⟨1, 1, 0, one_pos, by norm_num⟩

/-- A stream coordinate gives a nonconstant smooth mixer for the executed-block theorems. -/
theorem hyperUpdate_hypotheses_witness :
    ∃ M : (Fin 1 → Fin 1 → ℝ) → Fin 1 → Fin 1 → ℝ,
      ContDiff ℝ 1 M ∧ M (fun _ _ => 0) ≠ M (fun _ _ => 1) := by
  refine ⟨fun X _ _ => X 0 0, ?_, ?_⟩
  · rw [contDiff_pi]
    intro i
    rw [contDiff_pi]
    intro j
    exact contDiff_apply_apply ℝ ℝ (0 : Fin 1) (0 : Fin 1)
  · intro h
    have := congrFun (congrFun h 0) 0
    norm_num at this

/-- Nonzero feedback and source satisfy the truncation bounds without reducing transport-plus-feedback to identity. -/
theorem truncation_hypotheses_witness :
    ∃ (A B : ℕ → ℝ →L[ℝ] ℝ) (f : ℕ → ℝ) (a b : ℕ → ℝ),
      (∀ l, 1 ≤ a l) ∧ (∀ l, ‖A l‖ ≤ a l) ∧ (∀ l, ‖B l‖ ≤ b l) ∧
      (∀ l, 0 < b l) ∧ B 0 ≠ 0 ∧ f 0 ≠ 0 ∧
      (A 0 : ℝ →ₗ[ℝ] ℝ) + (B 0 : ℝ →ₗ[ℝ] ℝ) ≠ LinearMap.id := by
  refine ⟨fun _ => 0, fun _ => -(ContinuousLinearMap.id ℝ ℝ), fun _ => 1,
    fun _ => 1, fun _ => 1, fun _ => le_rfl, fun _ => by simp, fun _ => ?_,
    fun _ => one_pos, ?_, one_ne_zero, ?_⟩
  · simpa using ContinuousLinearMap.norm_id_le (𝕜 := ℝ)
  · intro h
    have := congrArg (fun g : ℝ →L[ℝ] ℝ => g 1) h
    norm_num at this
  · intro h
    have := LinearMap.congr_fun h 1
    norm_num at this

end HyperFeedback

theorem hyper_feedback_expansion_identity_holds : hyper_feedback_expansion_identity :=
  ⟨HyperFeedback.feedbackState_eq_sum, HyperFeedback.feedbackCoeff_eq_zero_of_lt, HyperFeedback.norm_sum_sq,
    HyperFeedback.gram_nonnegative, HyperFeedback.curve_coeffs_unique, HyperFeedback.gramPolynomial_eval,
    HyperFeedback.gramPolynomial_coeff, HyperFeedback.quadratic_gram_realized⟩

theorem hyper_feedback_secant_identity_holds : hyper_feedback_secant_identity :=
  ⟨HyperFeedback.hyperUpdate_line_deriv, HyperFeedback.hyperUpdate_secant,
    HyperFeedback.executed_stack_feedback, HyperFeedback.stack_difference_recurrence, HyperFeedback.stack_difference_eq_coeff_sum⟩

theorem hyper_feedback_truncation_identity_holds : hyper_feedback_truncation_identity :=
  ⟨HyperFeedback.feedbackCoeff_norm_le, HyperFeedback.feedback_truncation_le,
    HyperFeedback.feedback_truncation_uniform⟩

end TensorEngine
