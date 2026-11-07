/- Proofs of the HyperFeedback claims (`tensor_engine/claims/hyper_feedback.py`): the identity of each claim is the
   tuple of the theorems in `Proofs/HyperFeedback/` it states; the witnesses instantiate those theorems' hypotheses. -/
import Mathlib.Analysis.Calculus.ContDiff.Operations
import TensorEngine.Generated.HyperFeedback
import TensorEngine.Proofs.HyperFeedback.ExecutedBounds
import TensorEngine.Proofs.HyperFeedback.Sinkhorn

namespace TensorEngine

namespace HyperFeedback

/-- A strictly interior Gram triple satisfies the realisation hypotheses. -/
theorem quadratic_gram_hypotheses_witness :
    ∃ A B C : ℝ, 0 < A ∧ C ≠ 0 ∧ C ^ 2 < A * B :=
  ⟨1, 1, 1 / 2, one_pos, by norm_num, by norm_num⟩

/-- With the mixing read off the stream (`M = id`, one stream, one feature, no write), the executed secant
theorem holds with a nonzero integrated feedback. -/
theorem hyperUpdate_hypotheses_witness :
    let M : (Fin 1 → Fin 1 → ℝ) → Fin 1 → Fin 1 → ℝ := fun X => X
    let c : (Fin 1 → Fin 1 → ℝ) → Fin 1 → ℝ := fun _ => 0
    let β : (Fin 1 → Fin 1 → ℝ) → Fin 1 → ℝ := fun _ => 0
    let x : Fin 1 → Fin 1 → ℝ := 0
    let Δ : Fin 1 → Fin 1 → ℝ := fun _ _ => 1
    ∃ P Q : ℝ → (Fin 1 → Fin 1 → ℝ) →L[ℝ] (Fin 1 → Fin 1 → ℝ),
      Continuous P ∧ Continuous Q ∧
      (∀ t U, P t U = transportPart 1 (M (x + t • Δ)) (c (x + t • Δ)) (fderiv ℝ c (x + t • Δ) U)
          (β (x + t • Δ)) (fderiv ℝ β (x + t • Δ) U) U) ∧
      (∀ t U, Q t U = feedbackPart (fderiv ℝ M (x + t • Δ) U) (x + t • Δ)) ∧
      Ops.hyperUpdate 1 (x + Δ) (M (x + Δ)) (c (x + Δ)) (β (x + Δ)) - Ops.hyperUpdate 1 x (M x) (c x) (β x) =
        secantOperator P Δ + secantOperator Q Δ ∧
      secantOperator Q Δ ≠ 0 := by
  intro M c β x Δ
  obtain ⟨P, Q, hP, hQ, hPc, hQc, heq⟩ := hyperUpdate_secant 1 M c β contDiff_id contDiff_const
    contDiff_const x Δ
  refine ⟨P, Q, hP, hQ, hPc, hQc, heq, fun h0 => ?_⟩
  have hPQ : P = Q := by
    funext t
    ext U k r
    rw [hPc, hQc]
    fin_cases k
    fin_cases r
    simp [M, c, β, transportPart, feedbackPart, mul_comm]
  rw [hPQ, h0, add_zero] at heq
  have := congrFun (congrFun heq 0) 0
  simp [M, c, β, x, Δ, Ops.hyperUpdate_apply] at this

/-- Nonzero feedback and source satisfy the truncation bounds without reducing transport-plus-feedback to identity. -/
theorem truncation_hypotheses_witness :
    ∃ (A B : ℕ → ℝ →L[ℝ] ℝ) (f : ℕ → ℝ) (a b : ℕ → ℝ),
      (∀ l, 1 ≤ a l) ∧ (∀ l, ‖A l‖ ≤ a l) ∧ (∀ l, ‖B l‖ ≤ b l) ∧
      (∀ l, 0 < b l) ∧ B 0 ≠ 0 ∧ f 0 ≠ 0 ∧
      (A 0 : ℝ →ₗ[ℝ] ℝ) + (B 0 : ℝ →ₗ[ℝ] ℝ) ≠ LinearMap.id := by
  refine ⟨fun _ => 0, fun _ => -(ContinuousLinearMap.id ℝ ℝ), fun _ => 1,
    fun _ => 1, fun _ => 1, fun _ => le_rfl, fun _ => by simp, fun _ => ?_,
    fun _ => one_pos, ?_, one_ne_zero, ?_⟩
  · simp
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
    HyperFeedback.gramPolynomial_coeff, HyperFeedback.quadratic_gram_realized, HyperFeedback.norm_sum_le_mixture,
    HyperFeedback.norm_sum_eq_mixture_of_ray, HyperFeedback.stateRMS_sq_feedbackState,
    HyperFeedback.stateRMS_feedbackState_le_mixture, HyperFeedback.stateRMS_feedbackState_eq_mixture_of_ray,
    HyperFeedback.executed_stack_rms⟩

theorem hyper_feedback_secant_identity_holds : hyper_feedback_secant_identity :=
  ⟨HyperFeedback.hyperUpdate_line_deriv, HyperFeedback.hyperUpdate_secant,
    HyperFeedback.executed_stack_feedback, HyperFeedback.stack_difference_recurrence,
    HyperFeedback.stack_difference_eq_coeff_sum, HyperFeedback.sinkhorn_contDiff⟩

theorem hyper_feedback_truncation_identity_holds : hyper_feedback_truncation_identity :=
  ⟨HyperFeedback.feedbackCoeff_norm_le, HyperFeedback.feedback_truncation_le,
    HyperFeedback.feedback_truncation_uniform, HyperFeedback.norm_secantOperator_le,
    HyperFeedback.norm_secantOperator_le_segmentSup, HyperFeedback.executed_stack_truncation⟩

end TensorEngine
