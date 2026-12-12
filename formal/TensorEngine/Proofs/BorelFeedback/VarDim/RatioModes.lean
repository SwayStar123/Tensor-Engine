import TensorEngine.Proofs.BorelFeedback.VarDim.RatioMarginal
import TensorEngine.Proofs.BorelFeedback.VarDim.ObservationAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.JointLaw

open Set Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

universe u

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C) (f : Row K × Row L → ℝ)

/-- P446 3.2(4b): all upgrades along one ratio schedule, without box hypotheses. -/
lemma ratio_modes {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → EnvelopeMoments P .source c (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
    DistinctRows (K := K) P .source n (P.balanced ρ) := by
  obtain ⟨hb,he,hm,ha⟩ := ratio_marginal_modes.{u} P c f hρ h n w hn hw
  have hh := comp_to_hybrid h
  refine ⟨hb,he,hm,ha,distinct_rows_of_class_limits (hybrid_joint_borel P c f hh) ?_
    (schedule_min_tendsto hρ hn hw)⟩
  intro b g hg hB
  have hTest := hybrid_class_observation hh b hg hB
  apply ((vardim_hybrid_local.{0} hρ hTest).2.2 n w hn).1 hw
  simp only [allDraws,compl_univ,measure_empty,tendsto_const_nhds]

/-- P446 3.2(4b): bounded and polynomial modes need only the single positive limiting ratio. -/
theorem vardim_feedback_ratio_modes {ρ : C → ℝ} (hρ : ∀ b, 0 < ρ b) (h : ExactHyp P (P.balanced ρ) K c f)
    (n : ℕ → PosProfile C) (w : ℕ → ℝ) (hn : RatioSchedule n w ρ) (hw : Tendsto w atTop atTop) :
    ClassExchangeable P .source K ∧
    (TestBounded f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    (P.globalPoly K → EnvelopeMoments P .source c (K := K) n) ∧
    (P.globalPoly K → GlobalPoly f → MarginalModes P .source c f atTop n (fun _ => P.balanced ρ)) ∧
    ((TestBounded f ∨ (P.globalPoly K ∧ GlobalPoly f)) →
      (∃ s : ℕ, Summable (fun j => (w j)⁻¹ ^ s)) →
      ConditionalAS.{u} P .source c f n (fun _ => P.balanced ρ)) ∧
    DistinctRows (K := K) P .source n (P.balanced ρ) ∧
    (ConstantHyp P (P.balanced ρ) K →
      ∀ N : Set (Row K), MeasurableSet N → ∀ ε > (0 : ℝ), ∀ᶠ j in atTop,
      ∀ i : Fin (Width (n j)), i.val < (n j).1 c →
        |(matsLaw M (Width (n j)) {W | (Program.observe P .source c (k := K) (n j) W i).1 ∈ N}).toReal -
          (P.classLaw (P.balanced ρ) K c N).toReal| < ε) := by
  obtain ⟨hb, he, hm, ha, hd⟩ := ratio_modes P c f hρ h n w hn hw
  exact ⟨class_exchangeable P .source K (hybrid_joint_borel P c f (comp_to_hybrid h)),
    hb, he, hm, ha, hd, fun hc => ratio_setwise_rows P c hρ hc n w hn hw⟩

end TensorEngine.BorelFeedback.VarDim
