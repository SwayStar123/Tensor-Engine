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
  intro B hB ε hε
  let hp := mode_limit_prob h.standing
  let D := P.modeModel K hp
  let g := B.indicator (1 : Row K → ℝ)
  let f (x : Row (K+L)) := g (unpackAugmented x).1
  have hg : Measurable g := measurable_const.indicator hB
  have hb (x : Row K) : |g x| ≤ 1 := by
    by_cases hx : x ∈ B <;> simp [g, hx]
  have hfm : Measurable f :=
    hg.comp (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd L i))
  have hpack (u : Row K) (t : Row L) : f (Fin.append u t) = g u := by
    simp [f, unpackAugmented]
  have hf : f ∈ ModeTests P (fun j _ => P.coef j) K true := by
    refine ⟨hfm, ⟨1, fun x => hb _⟩, ?_⟩
    simp_rw [hpack]
    exact fixed_h1_comp h.standing le_rfl (h1_parameterFree hg ⟨1, 0, fun u => by simpa using hb u⟩ _ _)
  have hmean := ((bounded_row_modes.{0} (constant_hyp_to_hyp h) hp he).mean f hf).2 ε hε
  have hcenter : D.expectation f = ((P.pop K).law B).toReal := by
    change (∫ u, f (Fin.append u (P.pop K).θ) ∂(P.pop K).law) = _
    simp_rw [hpack]
    exact integral_indicator_one hB
  filter_upwards [hmean] with n hn i
  have hrow : (∫ W, f (D.row n W i) ∂(matsLaw M n)) =
      ((matsLaw M n) {W | P.run n K W i ∈ B}).toReal := by
    have hm := hB.preimage ((measurable_pi_apply i).comp (measurable_run_before h.standing n K le_rfl))
    change (∫ W, f (Fin.append (P.run n K W i) (P.evalScalars (P.run n K W))) ∂(matsLaw M n)) = _
    simp_rw [hpack]
    exact integral_indicator_one hm
  have hi := hn i
  change |(∫ W, f (D.row n W i) ∂(matsLaw M n)) - D.expectation f| < ε at hi
  rwa [hrow, hcenter] at hi

lemma joint_growth_moments (h : HybridHyp P K ∅ c) (hg : GlobalProgram P K)
    (hp : IsProbabilityMeasure (P.pop K).law) :
    ∀ p, (P.modeModel K hp).PolyRowMoments p :=
  fun p => joint_growth_upgrade h.standing hp p (joint_growth_coarse h hg hp p)
    (borel_feedback_master.{0} h (packed_norm_test_measurable p) (joint_growth_envelope_admitted h p)).1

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
