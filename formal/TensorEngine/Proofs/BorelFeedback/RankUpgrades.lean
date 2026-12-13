import TensorEngine.Proofs.BorelFeedback.Stage
import TensorEngine.Proofs.ProgramsAS.InvSq

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

universe u

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L} {c : Coefficients L}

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

/-- An unrestricted event is contained in its part on the rank event and the rank failure event. -/
private lemma remove_rank_restriction_le (P : Program M L) {k n : ℕ} (B : Set (Fin n → Row k)) :
    matsLaw M n (P.run n k ⁻¹' B) ≤
      matsLaw M n (P.run n k ⁻¹' (P.rankEvent ∩ B)) + matsLaw M n (P.run n k ⁻¹' P.rankEventᶜ) := by
  refine (measure_mono ?_).trans (measure_union_le _ _)
  intro x hx
  by_cases hxR : P.run n k x ∈ P.rankEvent
  · exact Or.inl ⟨hxR, hx⟩
  · exact Or.inr hxR

lemma rank_quantitative_upgrade (h : Standing P K) {F : Row K × Row L → ℝ} (hmF : Measurable F)
    (hr : TestRate P (fun _ => P.rankEvent) F) (hs : ScalarRate (k := K) P (fun _ => P.rankEvent))
    (he : P.badRate K (fun _ => P.rankEventᶜ)) :
    TestRate P (fun _ => Set.univ) F ∧ ASLimit.{u} P F := by
  have ht : TestRate P (fun _ => Set.univ) F := by
    intro ε hε
    simp only [Program.badRate, Set.univ_inter]
    exact Rate.FastRate.mono (fun n _ => remove_rank_restriction_le P _)
      (Rate.rateClosed_fastRate.add (hr ε hε) he)
  have hsc : ScalarRate (k := K) P (fun _ => Set.univ) := by
    intro ε hε
    simp only [Program.badRate, Set.univ_inter]
    exact Rate.FastRate.mono (fun n _ => remove_rank_restriction_le P _)
      (Rate.rateClosed_fastRate.add (hs ε hε) he)
  exact ⟨ht, as_of_test_and_scalar_rate h hmF ht hsc⟩

lemma rank_probability_upgrade {F : Row K × Row L → ℝ}
    (hr : TestRate P (fun _ => P.rankEvent) F)
    (he : Tendsto (fun n => matsLaw M n (P.run n K ⁻¹' P.rankEventᶜ)) atTop (𝓝 0)) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n (P.run n K ⁻¹' {G | ε ≤ |P.stat F G - P.center F|}))
      atTop (𝓝 0) := by
  intro ε hε
  have ht := Rate.rateIdeal_invSqRate.null (hr ε hε).invSqRate
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
    (by simpa only [zero_add] using ht.add he) (fun _ => bot_le)
    (fun _ => remove_rank_restriction_le P _)

lemma rank_eventual_upgrade {F : Row K × Row L → ℝ}
    (hr : TestRate P (fun _ => P.rankEvent) F)
    {Ω : Type u} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ) (hc : Coupled μ W)
    (he : ∀ᵐ w ∂μ, ∀ᶠ n in atTop, P.run n K (W n w) ∈ P.rankEvent) :
    ∀ᵐ w ∂μ, Tendsto (fun n => P.stat F (P.run n K (W n w))) atTop (𝓝 (P.center F)) := by
  classical
  let X (n : ℕ) (x : Idx M n → ℝ) : ℝ :=
    if P.run n K x ∈ P.rankEvent then P.stat F (P.run n K x) else P.center F
  have hX : ∀ ε > 0, Rate.InvSqRate (fun n => matsLaw M n {x | ε ≤ |X n x - P.center F|}) := by
    intro ε hε
    have hset (n : ℕ) :
        {x | ε ≤ |X n x - P.center F|} =
          P.run n K ⁻¹' (P.rankEvent ∩ {G | ε ≤ |P.stat F G - P.center F|}) := by
      ext x
      by_cases hx : P.run n K x ∈ P.rankEvent
      · simp [X, hx]
      · simp [X, hx, not_le_of_gt hε]
    simp_rw [hset]
    exact (hr ε hε).invSqRate
  have ht := ProgramsAS.ae_tendsto_of_invSq (μ := matsLaw M) hX μ W hc.1 hc.2
  filter_upwards [ht, he] with w htw hw
  apply htw.congr'
  filter_upwards [hw] with n hn
  simp [X, hn]

lemma prefix_rank_upgrades (h : Standing P K) {F : Row K × Row L → ℝ} (hmF : Measurable F)
    (hr : TestRate P (fun _ => P.rankEvent) F) (hs : ScalarRate (k := K) P (fun _ => P.rankEvent)) :
    RankUpgrades.{u} P F :=
  ⟨rank_quantitative_upgrade h hmF hr hs, rank_probability_upgrade hr, rank_eventual_upgrade hr⟩

end TensorEngine.BorelFeedback
