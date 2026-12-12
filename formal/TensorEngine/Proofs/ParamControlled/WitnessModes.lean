import TensorEngine.Proofs.ParamControlled.Witness
import TensorEngine.Proofs.ProgramsAS.InvSq

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NonSmooth

private abbrev p₀ := transposeExample
private abbrev P₀ := productLaw 1
private abbrev W₀ := productCoupling 1
private def rowZero : Fin p₀.K := ⟨0, by decide⟩

private lemma external_center_spec : externalExample.limit = p₀ := by
  have hφ : externalExample.limit.φ = p₀.φ := by
    funext a m u
    simp [externalExample, ExtSpec.atParam, transposeExample]
  change (Spec.mk p₀.mat p₀.tr p₀.σ externalExample.limit.φ p₀.ψ p₀.K : Spec 1) = p₀
  rw [hφ] <;> rfl

private lemma transpose_no_rank_failure (n : ℕ) (W : Idx 1 n → ℝ) :
    W ∉ p₀.noExternal.badRank 0 p₀.K n := by
  have h := externalExample_no_rank_failure externalExample.center n W
  unfold ExtSpec.badRank at h ⊢
  change ¬ ∃ a < externalExample.K, usedLater externalExample.mat externalExample.K a ∧
    externalExample.limit.pivotStar a = 0 ∧ externalExample.limit.pivot n a W ≠ 0 at h
  rw [external_center_spec] at h
  exact h

/-- The independent program and its readout meet the rate and almost-sure premises together. -/
lemma independent_hypotheses :
    ExtLocal externalExample ∧ externalExample.LocalTest exampleReadout ∧
    (∀ n, ∃ ω ω', independentExample n ω ≠ independentExample n ω') ∧
    (∀ n, Measurable (independentExample n)) ∧
    (∀ n, IndepFun (independentExample n) (W₀.weights n) P₀) ∧
    (∀ I : (ℕ → ENNReal) → Prop, RateIdeal I 2 →
      ParamCvI I P₀ independentExample externalExample.center ∧
      I (fun n => P₀ {ω | ω n ∈ externalExample.badRank (independentExample n ω) externalExample.K n})) ∧
    ConvergesAS P₀ independentExample externalExample.center ∧
    EventualRank externalExample W₀ independentExample :=
  ⟨external_hypotheses.1, example_readout_hypotheses.1, independentExample_nonconstant,
    independentExample_measurable, independentExample_indep,
    fun I hI => ⟨independentExample_rate I hI, independentExample_rank_rate I hI⟩,
    independentExample_as, independentExample_eventualRank⟩

private lemma anticipating_center : ConvergesAS P₀ anticipatingExample (fun _ : Fin 1 => 1) := by
  obtain ⟨_, _, _, _, _, has, _⟩ := external_hypotheses
  exact has

private lemma same_slice (a : ℕ) :
    (a < p₀.K → DegreeAtMost 1 (p₀.φ a) (fun b => p₀.mstar b)) ∧
    (a ≤ p₀.K → DegreeAtMost 2 (p₀.ψ a) (fun b => p₀.mstar b)) := by
  obtain ⟨_, hi, hm, _⟩ := external_hypotheses
  constructor
  · intro ha
    obtain ⟨δ, hδ, C, hC, hb⟩ := hi a ha
    refine ⟨δ,hδ,C,hC,fun m u hnear => ?_⟩
    have hn : ‖(m, externalExample.center) -
        ((fun b : Fin a => externalExample.limit.mstar b), externalExample.center)‖ ≤ δ := by
      rw [external_center_spec]
      exact max_le hnear (by simpa using hδ.le)
    have hh := hb (m, externalExample.center) u hn
    change |externalExample.limit.φ a m u| ≤ _ at hh
    rw [external_center_spec] at hh
    exact hh
  · intro ha
    obtain ⟨δ,hδ,C,hC,hb⟩ := hm a ha
    refine ⟨δ,hδ,C,hC,fun m u hnear => ?_⟩
    have hn : ‖(m, externalExample.center) -
        ((fun b : Fin a => externalExample.limit.mstar b), externalExample.center)‖ ≤ δ := by
      rw [external_center_spec]
      exact max_le hnear (by simpa using hδ.le)
    have hh := hb (m, externalExample.center) u hn
    change |externalExample.limit.ψ a m u| ≤ _ at hh
    rw [external_center_spec] at hh
    exact hh

/-- Use the first and transposed coordinates, but not the duplicate forward coordinate. -/
def mixedWitnessSet : Set ℕ := {0, 2}

private lemma witness_opp : OppCondition p₀ mixedWitnessSet := by
  intro a ha hS t ht hc
  simp only [mixedWitnessSet, Set.mem_insert_iff, Set.mem_singleton_iff] at hS
  have h2 : a = 2 := by omega
  subst a
  have ht2 : t ≠ 2 := by omega
  refine ⟨?_, 1, one_pos, 1, 0, zero_le_one, ?_⟩
  · by_cases hz : p₀.pivotStar t = 0
    · right
      refine rateIdeal_probRate.of_eq_zero fun n => ?_
      have heq : {w : Idx 1 n → ℝ | p₀.pivot n t w ≠ 0} = ∅ := by
        apply Set.eq_empty_of_forall_notMem
        intro w hw
        apply transpose_no_rank_failure n w
        exact ⟨t, ht.trans (by decide : 2 < p₀.K),
          ⟨2, Finset.mem_Ioo.2 ⟨ht, by decide⟩, rfl⟩, hz, hw⟩
      rw [heq, measure_empty]
    · exact Or.inl hz
  · intro m u _
    change |(if t = 2 then eg u 0 else 1 : ℝ)| ≤ _
    simp [ht2]

set_option maxHeartbeats 1000000 in
private lemma quartic_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A]
    [BorelSpace A] {c : A} (F : A → ℝ) (hF : Continuous F)
    (hFbound : ∀ m, ‖m-c‖ ≤ 1 → |F m| ≤ 2) :
    Admissible mixedWitnessSet 1 (fun m (u : Fin p₀.K → ℝ) => F m * u rowZero ^ 4) c (p₀.row p₀.K) := by
  have hC : Continuous (fun x : A × (Fin p₀.K → ℝ) => F x.1 * x.2 rowZero ^ 4) := by fun_prop
  have hb (m : A) (u : Fin p₀.K → ℝ) (hm : ‖m-c‖ ≤ 1) {B : ℝ} (hu : |u rowZero| ≤ B) :
      |F m * u rowZero ^ 4| ≤ 2 * (1+B)^4 := by
    rw [abs_mul, abs_pow]
    exact mul_le_mul (hFbound m hm)
      (pow_le_pow_left₀ (abs_nonneg _) (by linarith) _) (by positivity) (by norm_num)
  refine ⟨⟨hC.measurable, ae_of_all _ fun _ => hC.continuousAt, 1, one_pos, 2, 4, by norm_num,
    fun m u hm => hb m u hm (by simpa [Real.norm_eq_abs] using norm_le_pi_norm u rowZero)⟩,
    1, one_pos, 2, 0, 4, 0, by norm_num, le_rfl, by norm_num, ?_⟩
  intro m u hm
  have hsel : |u rowZero| ≤ maskedNorm mixedWitnessSet u := by
    classical
    let v (i : Fin p₀.K) := if (i : ℕ) ∈ mixedWitnessSet then u i else 0
    have hv : v rowZero = u rowZero := by simp [v, mixedWitnessSet, rowZero]
    rw [← hv, ← Real.norm_eq_abs]
    exact norm_le_pi_norm v rowZero
  refine (hb m u hm hsel).trans ?_
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  have hnon : 0 ≤ 1 + maskedNorm mixedWitnessSetᶜ u := add_nonneg zero_le_one (norm_nonneg _)
  rw [add_assoc]
  apply le_add_of_nonneg_right
  exact add_nonneg
    (mul_nonneg (pow_nonneg (add_nonneg zero_le_one (norm_nonneg _)) _) (Real.rpow_nonneg hnon _))
    (Real.rpow_nonneg hnon _)


private abbrev drivenWitness := p₀.withReadoutParam (fun _ : Fin 1 => 1)

/-- A quartic in selected coordinate zero with a genuinely parameter-dependent coefficient. -/
def selectedTest : drivenWitness.Test := fun m u => m.2 0 * u rowZero ^ 4

private lemma center_coord_bound (θ : Fin 1 → ℝ)
    (h : ‖θ - (fun _ => 1)‖ ≤ 1) : |θ 0| ≤ 2 := by
  have h0 : |θ 0 - 1| ≤ 1 := (by
    simpa only [Pi.sub_apply, Real.norm_eq_abs] using
      (norm_le_pi_norm (θ - fun _ => 1) (0 : Fin 1)).trans h)
  rw [abs_le] at h0 ⊢
  constructor <;> linarith [h0.1, h0.2]

private lemma selectedTest_admissible :
    Admissible mixedWitnessSet 1 selectedTest
      ((fun b => drivenWitness.limit.mstar b), drivenWitness.center) (drivenWitness.limit.row p₀.K) :=
  quartic_admissible (fun m : (Fin (p₀.K+1) → ℝ) × (Fin 1 → ℝ) => m.2 0)
    ((continuous_apply _).comp continuous_snd) fun m hm =>
      center_coord_bound m.2 ((norm_snd_le _).trans hm)

private lemma fixed_inputs :
    ∀ a < p₀.K, Admissible mixedWitnessSet 2 (p₀.φ a) (fun b => p₀.mstar b) (p₀.row a) :=
  fun a ha => degree_admissible _ (Or.inr rfl) rfl (transpose_hypotheses.2.1.input a ha) ((same_slice a).1 ha)

private lemma fixed_moments :
    ∀ b ≤ p₀.K, Admissible mixedWitnessSet 1 (p₀.ψ b) (fun c => p₀.mstar c) (p₀.row b) :=
  fun b hb => degree_admissible _ (Or.inl rfl) rfl (transpose_hypotheses.2.1.moment b hb) ((same_slice b).2 hb)

/-- A proper selected subset, with an opposite-class pivot check at the selected transpose. -/
lemma selected_mixed_hypotheses :
    ClassALoc p₀ ∧ mixedWitnessSet ≠ Set.univ ∧ OppCondition p₀ mixedWitnessSet ∧
    (∀ a < p₀.K, Admissible mixedWitnessSet 2 (p₀.φ a) (fun b => p₀.mstar b) (p₀.row a)) ∧
    (∀ b ≤ p₀.K, Admissible mixedWitnessSet 1 (p₀.ψ b) (fun c => p₀.mstar c) (p₀.row b)) ∧
    Admissible mixedWitnessSet 1 (fun (_ : Fin (p₀.K+1) → ℝ) (u : Fin p₀.K → ℝ) => u rowZero ^ 4)
      (fun b => p₀.mstar b) (p₀.row p₀.K) := by
  have hnot : mixedWitnessSet ≠ Set.univ := by
    intro h
    have h1 : (1 : ℕ) ∈ mixedWitnessSet := h.symm ▸ Set.mem_univ _
    simp [mixedWitnessSet] at h1
  refine ⟨transpose_hypotheses.2.1, hnot, witness_opp, fixed_inputs, fixed_moments, ?_⟩
  simpa only [one_mul] using (quartic_admissible (c := fun b : Fin (p₀.K+1) => p₀.mstar b)
    (fun _ => 1) continuous_const (by simp))

/-- The anticipative readout-only mode with eventual rank and a parameter-reading test. -/
lemma external_as_hypotheses :
    ClassALoc p₀ ∧ ConvergesAS P₀ anticipatingExample drivenWitness.center ∧
    EventualRank p₀.noExternal W₀ (zeroExternal 1) ∧ drivenWitness.LocalTest selectedTest :=
  ⟨transpose_hypotheses.2.1, anticipating_center,
    ae_of_all _ fun ω => Eventually.of_forall fun n => transpose_no_rank_failure n (ω n),
    selectedTest_admissible.1⟩

/-- Driven mixed-growth mode with a nonvacuous opposite-class condition and a quartic readout. -/
lemma selected_driven_hypotheses :
    ExtLocal drivenWitness ∧ ParamCvI ProbRate P₀ anticipatingExample drivenWitness.center ∧
    PrefixFree drivenWitness mixedWitnessSet ∧ DrivenOpp drivenWitness W₀ anticipatingExample mixedWitnessSet ∧
    (∀ a < p₀.K, Admissible mixedWitnessSet 2 (drivenWitness.φ a)
      ((fun b => p₀.mstar b), drivenWitness.center) (p₀.row a)) ∧
    (∀ b ≤ p₀.K, Admissible mixedWitnessSet 1 (drivenWitness.ψ b)
      ((fun c => p₀.mstar c), drivenWitness.center) (p₀.row b)) ∧
    Admissible mixedWitnessSet 1 selectedTest
      ((fun b => p₀.mstar b), drivenWitness.center) (p₀.row p₀.K) := by
  obtain ⟨_, _, _, _, hΘ, _⟩ := external_hypotheses
  refine ⟨extLocal_of_readoutOnly p₀ _ transpose_hypotheses.2.1, hΘ, ?_, ?_, ?_, ?_,
    selectedTest_admissible⟩
  · intro a ha hs b hb θ n G i
    rfl
  · intro a ha hs t ht hc
    have hp := (noExternal_opp p₀ transpose_hypotheses.2.1 witness_opp a ha hs t ht hc).1
    obtain ⟨δ,hδ,C,q,hC,hb⟩ := (witness_opp a ha hs t ht hc).2
    exact ⟨hp, δ,hδ,C,q,hC,fun m u hm => hb m.1 u ((norm_fst_le _).trans hm)⟩
  · intro a ha
    obtain ⟨hf,δ,hδ,C,α,r,s,hC,hα,hq,hb⟩ := fixed_inputs a ha
    exact ⟨localRegAt_prod_ignore _ hf,δ,hδ,C,α,r,s,hC,hα,hq,fun m u hm => hb m.1 u ((norm_fst_le _).trans hm)⟩
  · intro b hb
    obtain ⟨hf,δ,hδ,C,α,r,s,hC,hα,hq,hbound⟩ := fixed_moments b hb
    exact ⟨localRegAt_prod_ignore _ hf,δ,hδ,C,α,r,s,hC,hα,hq,fun m u hm =>
      hbound m.1 u ((norm_fst_le _).trans hm)⟩

/-- A coupled readout with the anticipating parameter and the fixed transpose program. -/
def externalTransferData : TestData (∀ n, Idx 1 n → ℝ) p₀.K 1 := by
  refine ⟨fun n ω => p₀.rows p₀.K n (ω n), p₀.row p₀.K, ?_, anticipatingExample, drivenWitness.center⟩
  exact measurable_pi_iff.2 fun j => (pb_global_row transpose_hypotheses.1 le_rfl j).1

/-- The external parameter multiplies the fourth power of an executed row coordinate. -/
def externalTransferTest (θ : Fin 1 → ℝ) (u : Fin p₀.K → ℝ) : ℝ := θ 0 * u rowZero ^ 4

/-- The row-only base estimates, limiting row moments, and anticipative test coexist on one coupling. -/
lemma external_transfer_hypotheses :
    let d := externalTransferData
    (∀ q : ℕ, Integrable (fun ξ => (1 + ‖d.limit ξ‖)^q) (stdPi p₀.K)) ∧
    LocalRegAt externalTransferTest d.center d.limit ∧
    ParamCvI SummableRate P₀ d.Θ d.center ∧ ConvergesAS P₀ d.Θ d.center ∧
    (∀ h, Measurable h → RegAt h d.limit → CvI SummableRate (fun _ => P₀)
      (d.read h) (∫ ξ, h (d.limit ξ) ∂(stdPi p₀.K))) ∧
    (∀ h, Measurable h → RegAt h d.limit → ConvergesAS P₀
      (d.read h) (∫ ξ, h (d.limit ξ) ∂(stdPi p₀.K))) := by
  let d := externalTransferData
  have hA := transpose_hypotheses.2.1
  have hr : p₀.rank SummableRate := fun u j hu hj hmat hz =>
    invSq_summable (fun _ => prob_le_one) (transpose_hypotheses.2.2.1 u j hu hj hmat hz)
  have hR := (global_stage_rate rateIdeal_summableRate).1 p₀ transpose_hypotheses.1 p₀.K le_rfl
    (pivotsOKI_of_rankStableI _ _ _ hr _)
  have hrate : ParamCvI SummableRate P₀ d.Θ d.center := by
    intro ε hε
    refine rateIdeal_summableRate.mono_eventually (b := fun _ => 0) (fun _ => prob_le_one) ?_
      rateIdeal_summableRate.zero
    filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε] with n hn
    have hbd (ω : ∀ n, Idx 1 n → ℝ) : ‖d.Θ n ω - d.center‖ ≤ 1 / ((n : ℝ) + 1) := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
      change ‖1 + Real.sin (∑ j, ω n j) / ((n : ℝ)+1) - 1‖ ≤ _
      rw [add_sub_cancel_left, Real.norm_eq_abs, abs_div, abs_of_nonneg (by positivity : 0 ≤ (n : ℝ)+1)]
      exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (by positivity)
    have he : {ω | ε ≤ ‖d.Θ n ω - d.center‖} = ∅ :=
      Set.eq_empty_of_forall_notMem fun ω hw => (not_lt_of_ge hw) ((hbd ω).trans_lt hn)
    rw [he, measure_empty]
  have hreg : LocalRegAt externalTransferTest d.center d.limit :=
    (quartic_admissible (fun θ : Fin 1 → ℝ => θ 0) (continuous_apply _) center_coord_bound).1
  refine ⟨limit_row_integrable drivenWitness le_rfl hA, hreg, hrate, anticipating_center, ?_, ?_⟩
  · intro h hm hh
    exact (hR.2.1 h hm hh).transport rateIdeal_summableRate W₀.measurable W₀.marginal
  · intro h hm hh
    exact ae_tendsto_of_summable (hR.2.1 h hm hh) P₀ W₀.weights W₀.measurable W₀.marginal

end TensorEngine.Programs.GenX.ParamControlled
