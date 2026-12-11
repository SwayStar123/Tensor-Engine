-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.BorelFeedback.Transfer
import TensorEngine.Proofs.ProgramsAS.InvSq

open Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- Finite resampling preserves the law of Borel events on the complete G-array. -/
lemma resampled_event_rate (h : Standing P K) {B : ∀ n, Set (Fin n → Row K)}
    (hm : ∀ n, MeasurableSet (B n))
    (hr : resRate (k := K) (fun n => P.resampled ⁻¹' B n)) :
    P.badRate K B := by
  sorry

lemma scalar_dev_borel (h : Standing P K) (q : StagePolicy L) (n : ℕ) (ε : ℝ) :
    MeasurableSet ((q.event P : Set (Fin n → Row K)) ∩
      {G | ε ≤ ‖P.evalScalars G - (P.pop K).θ‖}) := by
  sorry

lemma test_dev_borel (h : Standing P K) (q : StagePolicy L) (n : ℕ) (ε : ℝ)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) :
    MeasurableSet ((q.event P : Set (Fin n → Row K)) ∩
      {G | ε ≤ |P.stat F G - P.center F|}) := by
  sorry

/-- The restricted mode transfers its test using an empirical embedding close to the frozen surrogate. -/
lemma restricted_terminal_rate (h : (StagePolicy.restricted (L := L)).Valid P K)
    (hs : (StagePolicy.restricted (L := L)).Invariant P K)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hf : P.osc F) :
    ∀ ε > 0, resRate (k := K) fun n => (P.resampled ⁻¹' (P.rankEvent : Set (Fin n → Row K))) ∩
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} := by
  sorry

/-- Exact reconstruction plus vanishing empirical dead errors transfers hybrid tests. -/
lemma hybrid_terminal_rate {dead : Set ℕ} {c : Coefficients L} (h : HybridHyp P K dead c)
    (hs : (StagePolicy.hybrid dead c).Invariant P K)
    {F : Row K × Row L → ℝ} (hFm : Measurable F) (hf : P.deadOsc dead c F) :
    ∀ ε > 0, resRate (k := K) fun _ =>
      {E | ε ≤ |P.stat F (P.resampled E) - P.center F|} := by
  sorry

/-- Transport both test and scalar rates from the resampling space to execution. -/
lemma rates_of_feedback_stage (q : StagePolicy L) (h : q.Valid P K) (hs : q.Invariant P K) :
    ScalarRate (k := K) P (fun _ => q.event P) ∧
    ∀ F : Row K × Row L → ℝ, Measurable F → q.Test P F → TestRate P (fun _ => q.event P) F := by
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  refine ⟨fun ε hε => resampled_event_rate hP (fun n => scalar_dev_borel hP q n ε) ?_, ?_⟩
  · simpa only [Set.preimage_inter, Set.preimage_ofPred_eq] using hs.2.2 ε hε
  · intro F hm hf ε hε
    apply resampled_event_rate hP (fun n => test_dev_borel hP q n ε hm)
    cases q with
    | restricted =>
      simpa only [StagePolicy.event, Set.preimage_inter, Set.preimage_ofPred_eq]
        using restricted_terminal_rate h hs hm hf ε hε
    | hybrid dead c =>
      simpa only [StagePolicy.event, Set.preimage_univ, Set.univ_inter, Set.preimage_ofPred_eq]
        using hybrid_terminal_rate h hs hm hf ε hε

/-- One test's almost-sure limit on arbitrary width couplings. -/
lemma as_test_from_rate {F : Row K × Row L → ℝ} (ht : TestRate P (fun _ => Set.univ) F)
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n K (W n w))) atTop (𝓝 (P.center F)) := by
  refine TensorEngine.ProgramsAS.ae_tendsto_of_invSq
    (μ := matsLaw M) (X := fun n W' => P.stat F (P.run n K W')) (c := P.center F)
    (fun ε hε => ?_) μ W hc.1 hc.2
  simpa only [Program.badRate, Set.univ_inter, Set.preimage_ofPred_eq] using (ht ε hε).invSqRate

/-- Combine the scalar coordinate rate and first Borel–Cantelli to get a.s. norm convergence. -/
lemma as_scalars_from_rate (ht : ScalarRate (k := K) P (fun _ => Set.univ))
    {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.evalScalars (P.run n K (W n w))) atTop (𝓝 (P.pop K).θ) := by
  have hr : ∀ ε > 0, TensorEngine.Rate.InvSqRate fun n =>
      matsLaw M n {W' | ε ≤ ‖P.evalScalars (P.run n K W') - (P.pop K).θ‖} := by
    intro ε hε
    simpa only [Program.badRate, Set.univ_inter, Set.preimage_ofPred_eq] using (ht ε hε).invSqRate
  have hh := TensorEngine.ProgramsAS.ae_tendsto_of_invSq (μ := matsLaw M)
    (X := fun n W' => ‖P.evalScalars (P.run n K W') - (P.pop K).θ‖) (c := 0)
    (fun ε hε => by simpa only [sub_zero, abs_of_nonneg (norm_nonneg _)] using hr ε hε) μ W hc.1 hc.2
  exact hh.mono fun _ hw => tendsto_iff_norm_sub_tendsto_zero.2 hw

lemma as_of_test_and_scalar_rate {F : Row K × Row L → ℝ} (_h : Standing P K) (_hF : Measurable F)
    (ht : TestRate P (fun _ => Set.univ) F) (hs : ScalarRate (k := K) P (fun _ => Set.univ)) : ASLimit P F :=
  fun μ W hc => (as_test_from_rate ht μ W hc).and (as_scalars_from_rate hs μ W hc)

end TensorEngine.BorelFeedback
