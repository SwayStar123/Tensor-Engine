-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ModeBridge
import TensorEngine.Proofs.BorelFeedback.ModeGrowth

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

lemma constant_setwise (h : ConstantHyp P K) (he : AugmentedExchangeable P K)
    (hm : ∀ g : Row K → ℝ, Measurable g → Programs.Measurable.PolyBounded g →
      TestRate P (fun _ => Set.univ) (fun x => g x.1)) : SetwiseRows P K := by
  sorry

lemma constant_modes_restrict (h : ConstantHyp P K) (hp : IsProbabilityMeasure (P.pop K).law)
    (b : Bool) (hm : (P.modeModel K hp).Modes.{u} (ModeTests P (fun j _ => P.coef j) K b)) :
    (P.modeModel K hp).Modes.{u} (ConstantModeTests P K b) := by
  sorry

/-- Thm 1.4: apply the existing modes calculus to the augmented rows; the limit repeats the deterministic scalar. -/
theorem borel_feedback_modes (h : HybridHyp P K ∅ c) :
    AugmentedExchangeable P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ModeTests P c K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.reducedLaw K) (P.pop K).θ (P.comp c F) →
        Measurable F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ModeTests P c K false)) := by
  have hp := mode_limit_prob h.standing
  have he := permute_feedback h.standing
  refine ⟨he, hp, bounded_row_modes h hp he, ?_, ?_⟩
  · intro F hF hm _
    exact (borel_feedback_master.{u} h hm hF).2.2
  · intro hg
    have hm := joint_growth_moments h hg hp
    exact ⟨hm, polynomial_row_modes h hp he hm⟩

/-- Thm 1.4 under 1.1A: additionally the row law converges setwise. -/
theorem borel_feedback_modes_constant (h : ConstantHyp P K) :
    AugmentedExchangeable P K ∧ SetwiseRows P K ∧
    ∃ hp : IsProbabilityMeasure (P.pop K).law,
      (P.modeModel K hp).Modes.{u} (ConstantModeTests P K true) ∧
      (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → BoundedTest F → ASLimit.{u} P F) ∧
      (GlobalProgram P K → (∀ p, (P.modeModel K hp).PolyRowMoments p) ∧
        (P.modeModel K hp).Modes.{u} (ConstantModeTests P K false)) := by
  obtain ⟨he, hp, hb, ha, hg⟩ := borel_feedback_modes.{u} (constant_hyp_to_hyp h)
  refine ⟨he, constant_setwise h he (fun g hm hg => ((borel_feedback_constant.{u} h).2 g hm hg).1), hp,
    constant_modes_restrict h hp true hb, ?_, ?_⟩
  · intro F hF
    exact ha F (fixed_h1_comp h.standing le_rfl hF) hF.1.1
  · intro hs
    exact ⟨(hg hs).1, constant_modes_restrict h hp false (hg hs).2⟩

end TensorEngine.BorelFeedback
