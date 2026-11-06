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
    ∃ A B C : ℝ, 0 < A ∧ C ≠ 0 ∧ C ^ 2 < A * B :=
  ⟨1, 1, 1 / 2, one_pos, by norm_num, by norm_num⟩

/-- Nonconstant smooth mixing, write, and branch functions satisfy the executed secant theorem. -/
theorem hyperUpdate_hypotheses_witness :
    let M : (Fin 2 → Fin 2 → ℝ) → Fin 2 → Fin 2 → ℝ := fun X _ _ => X 0 0
    let c : (Fin 2 → Fin 2 → ℝ) → Fin 2 → ℝ := fun X _ => X 0 1
    let β : (Fin 2 → Fin 2 → ℝ) → Fin 2 → ℝ := fun X _ => X 1 0
    M (fun _ _ => 0) ≠ M (fun _ _ => 1) ∧
      c (fun _ _ => 0) ≠ c (fun _ _ => 1) ∧
      β (fun _ _ => 0) ≠ β (fun _ _ => 1) ∧
      ∃ P Q : ℝ → (Fin 2 → Fin 2 → ℝ) →L[ℝ] (Fin 2 → Fin 2 → ℝ),
        Continuous P ∧ Continuous Q := by
  dsimp
  refine ⟨by intro h; have := congrFun (congrFun h 0) 0; norm_num at this,
    by intro h; have := congrFun h 0; norm_num at this,
    by intro h; have := congrFun h 0; norm_num at this, ?_⟩
  have hM : ContDiff ℝ 1 (fun X : Fin 2 → Fin 2 → ℝ => fun (_ _ : Fin 2) => X 0 0) := by
    fun_prop
  have hc : ContDiff ℝ 1 (fun X : Fin 2 → Fin 2 → ℝ => fun (_ : Fin 2) => X 0 1) := by
    fun_prop
  have hβ : ContDiff ℝ 1 (fun X : Fin 2 → Fin 2 → ℝ => fun (_ : Fin 2) => X 1 0) := by
    fun_prop
  obtain ⟨P, Q, hP, hQ, _⟩ := hyperUpdate_secant 1
    (fun X : Fin 2 → Fin 2 → ℝ => fun (_ _ : Fin 2) => X 0 0)
    (fun X : Fin 2 → Fin 2 → ℝ => fun (_ : Fin 2) => X 0 1)
    (fun X : Fin 2 → Fin 2 → ℝ => fun (_ : Fin 2) => X 1 0) hM hc hβ
    (fun (_ _ : Fin 2) => 0) (fun (_ _ : Fin 2) => 1)
  exact ⟨P, Q, hP, hQ⟩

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
  ⟨HyperFeedback.feedbackState_eq_sum, HyperFeedback.feedbackCoeff_vanishes, HyperFeedback.norm_sum_sq,
    HyperFeedback.gram_nonnegative, HyperFeedback.gram_antidiagonal_eq_of_norm_sq_eq, HyperFeedback.gramPolynomial_eval,
    HyperFeedback.gramPolynomial_coeff, HyperFeedback.quadratic_gram_realized⟩

theorem hyper_feedback_secant_identity_holds : hyper_feedback_secant_identity :=
  ⟨HyperFeedback.hyperUpdate_line_deriv, HyperFeedback.hyperUpdate_secant,
    HyperFeedback.executed_stack_feedback, HyperFeedback.stack_difference_recurrence, HyperFeedback.stack_difference_eq_coeff_sum⟩

theorem hyper_feedback_truncation_identity_holds : hyper_feedback_truncation_identity :=
  ⟨HyperFeedback.feedbackCoeff_norm_le, HyperFeedback.feedback_truncation_le,
    HyperFeedback.feedback_truncation_uniform⟩

end TensorEngine
