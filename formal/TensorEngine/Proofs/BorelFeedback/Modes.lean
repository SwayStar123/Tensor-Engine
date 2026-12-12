import TensorEngine.Proofs.BorelFeedback.Master
import TensorEngine.Proofs.BorelFeedback.VarDim.SquareModes

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

/-- Augmented-row modes with the deterministic population scalar repeated in each limit row. -/
theorem borel_feedback_modes (h : HybridHyp P K ∅ c) :
    AugmentedExchangeable P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ModeTests P c K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F) →
        Measurable F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ModeTests P c K false)) := by
  have hp := mode_limit_prob h.standing
  have hv := (VarDim.square_valid P h.standing (.hybrid ∅ c)).2 h
  have hB := VarDim.valid_jointBorel hv
  have he := (VarDim.square_exchangeable P hB).1 (VarDim.class_exchangeable _ _ _ hB)
  refine ⟨he,hp,VarDim.square_row_modes P h hp he true (by simp),?_,?_⟩
  · intro F hF hm _
    exact (borel_feedback_master.{u} h hm hF).2.2
  · intro hg
    exact ⟨VarDim.square_poly_moments P h hg hp,VarDim.square_row_modes P h hp he false (fun _ => hg)⟩

/-- Frozen coefficients additionally give setwise convergence of the G-row law. -/
theorem borel_feedback_modes_constant (h : ConstantHyp P K) :
    AugmentedExchangeable P K ∧ SetwiseRows P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ConstantModeTests P K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ConstantModeTests P K false)) := by
  obtain ⟨he, hp, hb, ha, hg⟩ := borel_feedback_modes.{u} (constant_hyp_to_hyp h)
  refine ⟨he, VarDim.square_setwise P h, hp,
    constant_modes_restrict h hp true hb, ?_, ?_⟩
  · intro F hF
    exact ha F (fixed_h1_comp h.standing le_rfl hF) hF.1.1
  · intro hs
    exact ⟨(hg hs).1, constant_modes_restrict h hp false (hg hs).2⟩

end TensorEngine.BorelFeedback
