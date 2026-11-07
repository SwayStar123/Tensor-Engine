/- The RMS mixture bound and the certified truncation instantiated on two executed `Ops.hyperUpdate` stacks. -/
import TensorEngine.Proofs.HyperFeedback.Executed
import TensorEngine.Proofs.HyperFeedback.Rms
import TensorEngine.Proofs.HyperFeedback.Truncation

open Finset

namespace TensorEngine.HyperFeedback

variable {n d : ℕ}

/-- For two executed stacks, the RMS of their difference is at most the sum of its feedback-pass parts' RMS, with
equality when the parts lie on a common ray. -/
theorem executed_stack_rms (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (hMplus : ∀ l, ContDiff ℝ 1 (Mplus l)) (hcplus : ∀ l, ContDiff ℝ 1 (cplus l))
    (hβplus : ∀ l, ContDiff ℝ 1 (βplus l))
    (Xplus Xminus : ℕ → Fin n → Fin d → ℝ)
    (hplus : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l)))
    (hminus : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))) (L : ℕ) :
    ∃ P Q : ℕ → ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      (∀ l, Continuous (P l) ∧ Continuous (Q l)) ∧
      (∀ l t U, P l t U = transportPart (σ l) (Mplus l (seg Xminus Xplus l t))
        (cplus l (seg Xminus Xplus l t)) (fderiv ℝ (cplus l) (seg Xminus Xplus l t) U)
        (βplus l (seg Xminus Xplus l t)) (fderiv ℝ (βplus l) (seg Xminus Xplus l t) U) U) ∧
      (∀ l t U, Q l t U = feedbackPart (fderiv ℝ (Mplus l) (seg Xminus Xplus l t) U)
        (seg Xminus Xplus l t)) ∧
      stateRMS (Xplus L - Xminus L) ≤
        ∑ k ∈ range (L + 1), stateRMS (feedbackCoeff (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L k) ∧
      ∀ u : Fin n → Fin d → ℝ, (∀ k, ∃ c : ℝ, 0 ≤ c ∧
          feedbackCoeff (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L k = c • u) →
        stateRMS (Xplus L - Xminus L) =
          ∑ k ∈ range (L + 1), stateRMS (feedbackCoeff (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
            (cplus l (Xminus l)) (βplus l (Xminus l)) -
          Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
            (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L k) := by
  obtain ⟨P, Q, hc, hP, hQ, hstate, -⟩ := executed_stack_feedback σ Mplus Mminus cplus cminus βplus βminus
    hMplus hcplus hβplus Xplus Xminus hplus hminus L
  refine ⟨P, Q, hc, hP, hQ, ?_, fun u hray => ?_⟩
  · simpa [hstate] using stateRMS_feedbackState_le_mixture _ _ _ (Xplus 0 - Xminus 0) L 1
  · simpa [hstate] using stateRMS_feedbackState_eq_mixture_of_ray _ _ _ _ u L hray zero_le_one

/-- For two executed stacks, truncating their feedback expansion after `r` passes errs by at most the certified
bound with `a_l = max 1 (sup_t ‖P_l t‖)` and `b_l = sup_t ‖Q_l t‖`, the suprema of the plus block's
transport-plus-write and feedback part norms over the segment from `X⁻_l` to `X⁺_l`. -/
theorem executed_stack_truncation (σ : ℕ → ℝ)
    (Mplus Mminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → Fin n → ℝ)
    (cplus cminus : ℕ → (Fin n → Fin d → ℝ) → Fin n → ℝ)
    (βplus βminus : ℕ → (Fin n → Fin d → ℝ) → Fin d → ℝ)
    (hMplus : ∀ l, ContDiff ℝ 1 (Mplus l)) (hcplus : ∀ l, ContDiff ℝ 1 (cplus l))
    (hβplus : ∀ l, ContDiff ℝ 1 (βplus l))
    (Xplus Xminus : ℕ → Fin n → Fin d → ℝ)
    (hplus : ∀ l, Xplus (l + 1) = Ops.hyperUpdate (σ l) (Xplus l) (Mplus l (Xplus l))
      (cplus l (Xplus l)) (βplus l (Xplus l)))
    (hminus : ∀ l, Xminus (l + 1) = Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
      (cminus l (Xminus l)) (βminus l (Xminus l))) (L : ℕ) :
    ∃ P Q : ℕ → ℝ → (Fin n → Fin d → ℝ) →L[ℝ] (Fin n → Fin d → ℝ),
      (∀ l, Continuous (P l) ∧ Continuous (Q l)) ∧
      (∀ l t U, P l t U = transportPart (σ l) (Mplus l (seg Xminus Xplus l t))
        (cplus l (seg Xminus Xplus l t)) (fderiv ℝ (cplus l) (seg Xminus Xplus l t) U)
        (βplus l (seg Xminus Xplus l t)) (fderiv ℝ (βplus l) (seg Xminus Xplus l t) U) U) ∧
      (∀ l t U, Q l t U = feedbackPart (fderiv ℝ (Mplus l) (seg Xminus Xplus l t) U)
        (seg Xminus Xplus l t)) ∧
      Xplus L - Xminus L =
        feedbackState (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
          (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
          (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
              (cplus l (Xminus l)) (βplus l (Xminus l)) -
            Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
              (cminus l (Xminus l)) (βminus l (Xminus l)))
          (Xplus 0 - Xminus 0) L 1 ∧
      ∀ (r : ℕ) (z : ℝ), 0 ≤ z →
        ‖feedbackState (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
            (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
            (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                (cplus l (Xminus l)) (βplus l (Xminus l)) -
              Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                (cminus l (Xminus l)) (βminus l (Xminus l)))
            (Xplus 0 - Xminus 0) L z -
          ∑ k ∈ range (r + 1), z ^ k •
            feedbackCoeff (fun l => (secantOperator (P l) : _ →ₗ[ℝ] _))
              (fun l => (secantOperator (Q l) : _ →ₗ[ℝ] _))
              (fun l => Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l))
                  (cplus l (Xminus l)) (βplus l (Xminus l)) -
                Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l))
                  (cminus l (Xminus l)) (βminus l (Xminus l)))
              (Xplus 0 - Xminus 0) L k‖ ≤
          (‖Xplus 0 - Xminus 0‖ + ∑ l ∈ range L,
              ‖Ops.hyperUpdate (σ l) (Xminus l) (Mplus l (Xminus l)) (cplus l (Xminus l))
                  (βplus l (Xminus l)) -
                Ops.hyperUpdate (σ l) (Xminus l) (Mminus l (Xminus l)) (cminus l (Xminus l))
                  (βminus l (Xminus l))‖) *
            (∏ l ∈ range L, max 1 (segmentSup (P l))) *
            Real.exp (z * ∑ l ∈ range L, segmentSup (Q l) / max 1 (segmentSup (P l))) *
            (z * ∑ l ∈ range L, segmentSup (Q l) / max 1 (segmentSup (P l))) ^ (r + 1) /
              (r + 1).factorial := by
  obtain ⟨P, Q, hc, hP, hQ, hstate, -⟩ := executed_stack_feedback σ Mplus Mminus cplus cminus βplus βminus
    hMplus hcplus hβplus Xplus Xminus hplus hminus L
  refine ⟨P, Q, hc, hP, hQ, hstate, fun r z hz => ?_⟩
  exact feedback_truncation_le (fun l => secantOperator (P l)) (fun l => secantOperator (Q l)) _ _
    (fun l => max 1 (segmentSup (P l))) (fun l => segmentSup (Q l)) (fun _ => le_max_left _ _)
    (fun l => (norm_secantOperator_le_segmentSup _ (hc l).1).trans (le_max_right _ _))
    (fun l => norm_secantOperator_le_segmentSup _ (hc l).2) L r z hz

end TensorEngine.HyperFeedback
