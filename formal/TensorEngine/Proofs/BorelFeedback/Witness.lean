import TensorEngine.Proofs.BorelFeedback.ExactWitness
import TensorEngine.Proofs.BorelFeedback.Master

open Finset Filter MeasureTheory ProbabilityTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs.Measurable (PolyMoments PolyBounded measurable_eg polyBounded_eg)

open TensorEngine.Programs

lemma witness_interp : PolyMoments (exactWitness.pop 3).law ∧
    H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ witnessTest ∧
    H1 (exactWitness.pop 3).law (exactWitness.pop 3).θ (fun x => x.2 0) := by
  obtain ⟨hp, hm⟩ := probability_moments_pop standing_exactWitness 3 le_rfl
  letI := hp
  exact ⟨hm, witness_11a.2.1, h1_parameter_coord _ _ 0⟩

private lemma cutoff_oscillation :
    H2b (exactWitness.pop 1).law (0 : Row 1 →L[ℝ] Row 1)
      (0 : Row 1) (fun x => x.1.2 0 + x.2 0) := by
  let ν := (exactWitness.pop 1).law
  letI : IsProbabilityMeasure ν := (probability_moments_pop standing_exactWitness 1 (by decide)).1
  let D : ℝ → Row 1 → ℝ := fun r _ => 2*r
  have hEnv : Envelope ν 1 D := by
    refine ⟨one_pos, ⟨2, 0, fun r hr hr₁ => ⟨measurable_const, fun u => ?_⟩⟩,
      fun r _ _ => integrable_const _, ?_⟩
    · simp only [D,pow_zero,mul_one]
      constructor <;> linarith
    · have hc : Continuous (fun r : ℝ => 2*r) := continuous_const.mul continuous_id
      have h : Tendsto (fun r : ℝ => 2*r) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
        simpa only [mul_zero] using (hc.tendsto (0:ℝ)).mono_left nhdsWithin_le_nhds
      simpa [D,ν,integral_const] using h
  have hMe : Measurable (fun x : (Row 1 × Row 1) × Row 1 => x.1.2 0 + x.2 0) :=
    ((measurable_pi_apply _).comp (measurable_snd.comp measurable_fst)).add
      ((measurable_pi_apply _).comp measurable_snd)
  refine ⟨1, 1, 1, ∅, D, hMe, hEnv, MeasurableSet.empty, measure_empty, ?_, ?_⟩
  · intro u v t ht
    have h₁ := norm_le_pi_norm v 0
    have h₂ := norm_le_pi_norm t 0
    have ht' : ‖t‖ ≤ 1 := by simpa using ht
    rw [pow_one, one_mul]
    exact (abs_add_le _ _).trans (by
      rw [← Real.norm_eq_abs, ← Real.norm_eq_abs]
      linarith [norm_nonneg u])
  · intro r hr hr₁ u hu v t hv ht
    have hv' : ‖v‖ ≤ r := by simpa using hv
    have ht' : ‖t‖ ≤ r := by simpa using ht
    have h₁ : |v 0| ≤ r := by
      simpa only [Real.norm_eq_abs] using (norm_le_pi_norm v (0 : Fin 1)).trans hv'
    have h₂ : |t 0| ≤ r := by
      simpa only [Real.norm_eq_abs] using (norm_le_pi_norm t (0 : Fin 1)).trans ht'
    simp only [ContinuousLinearMap.zero_apply, Pi.zero_apply, add_zero, sub_zero]
    exact (abs_add_le _ _).trans (by
      dsimp [D]
      linarith only [h₁, h₂])

/-- The singular coordinate moves with the parameter through the map u ↦ t₀u. -/
lemma witness_cutoff :
    H2b (exactWitness.pop 1).law (0 : Row 1 →L[ℝ] Row 1)
      (0 : Row 1) (fun x => x.1.2 0 + x.2 0) ∧
    H1 (exactWitness.pop 1).law (0 : Row 1) (fun x => x.2 0 * x.1 0 + x.2 0) := by
  refine ⟨cutoff_oscillation, ?_⟩
  obtain ⟨_, _, _, _, _, h⟩ := cutoff_oscillation
  let B (t : Row 1) := t 0 • ContinuousLinearMap.id ℝ (Row 1)
  have hB : Continuous B := (continuous_apply _).smul continuous_const
  exact (borel_feedback_cutoff (probability_moments_pop standing_exactWitness 1 (by decide)).2 h).2
    B hB.measurable hB.continuousAt (by simp [B])

lemma witness_smoothing :
    Measurable (fun x : Row 1 × ℝ => if 0 < x.2 then (1 : ℝ) else 0) ∧
    ∀ (u : Row 1) (y : ℝ), |(if 0 < y then (1 : ℝ) else 0)| ≤ 1 * (1 + ‖u‖ + |y|) ^ (0 : ℕ) := by
  refine ⟨measurable_const.ite (measurableSet_lt measurable_const measurable_snd) measurable_const, ?_⟩
  intro u y
  split_ifs <;> norm_num

lemma witness_selector : ∃ q : ℕ ≃ ℚ, selectorTarget q ≠ ∅ := by
  let q : ℕ ≃ ℚ := (Denumerable.eqv ℚ).symm
  exact ⟨q, (baire_target_regular q).2.2.1.nonempty_iff.2 inferInstance |>.ne_empty⟩

/-- The square samples of the positive initial Gaussian coordinate and its empirical mean. -/
def transferWitness : Sample ℕ 1 1 where
  Ω n := Idx 1 (n+1) → ℝ
  measurableSpace _ := inferInstance
  P n := matsLaw 1 (n+1)
  size n := n+1
  row n i W := exactWitness.run (n+1) 1 W i
  param n W := exactWitness.evalScalars (exactWitness.run (n+1) 1 W)

private lemma transferWitness_row_law (n : ℕ) (i : Fin (n+1)) :
    (transferWitness.P n).map (transferWitness.row n i) = (exactWitness.pop 1).law := by
  have he : transferWitness.row n i = singletonRow ∘ (fun W => gaussianColumn 0 W i) := by
    funext W j
    have hj : j = 0 := Subsingleton.elim _ _
    subst j
    exact first_run_const exactWitness (by decide) (fun _ _ => rfl) W i
  have hm : Measurable (fun W => gaussianColumn (M := 1) 0 W i) :=
    (measurable_pi_apply i).comp (measurable_gaussianColumn 0)
  rw [he]
  change (matsLaw 1 (n+1)).map (singletonRow ∘ (fun W => gaussianColumn 0 W i)) = _
  rw [← Measure.map_map measurable_singletonRow hm]
  change ((matsLaw 1 (n+1)).map (fun W => gaussianColumn 0 W i)).map singletonRow =
    (exactWitness.pop 1).law
  rw [gaussianColumn_coordinate_law 0 i, first_pop_gaussian_map exactWitness rfl]

lemma witness_transfer :
    TransferReady transferWitness (exactWitness.pop 1).law (exactWitness.pop 1).θ
      atTop (fun n => n+1) (fun _ => Set.univ) (fun _ => Set.univ) ∧
    PolyMoments (exactWitness.pop 1).law ∧
    H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x => x.1 0 + x.2 0) := by
  have hs : Standing exactWitness 1 :=
    ⟨fun k hk => standing_exactWitness.input k (by omega),
      fun k hk => standing_exactWitness.inputGrowth k (by omega),
      fun _ => le_rfl, standing_exactWitness.scalar⟩
  have hconst : ConstantHyp exactWitness 1 := by
    refine ⟨hs, ⟨?_, ?_⟩, ?_⟩
    · intro k hk
      have hk0 : k = 0 := by omega
      subst k
      exact h1_const _ _ 1
    · intro j
      change H1 (exactWitness.pop 1).law (exactWitness.pop 1).θ (fun x : Row 1 × Row 1 => x.1 0)
      refine h1_parameterFree (measurable_pi_apply 0) ⟨1, 1, fun u => ?_⟩ _ _
      rw [← Real.norm_eq_abs, pow_one, one_mul]
      exact (norm_le_pi_norm u (0 : Fin 1)).trans (le_add_of_nonneg_left zero_le_one)
    · intro k hk hz
      have hk0 : k = 0 := by omega
      subst k
      exact (exactWitness_pivot_zero.ne' hz).elim
  have hrow (n : ℕ) (i : Fin (n+1)) : Measurable (transferWitness.row n i) :=
    (measurable_pi_apply i).comp (measurable_run_before hs (n+1) 1 le_rfl)
  have hpars (n : ℕ) : Measurable (transferWitness.param n) :=
    (measurable_evalScalars hs (n+1) 1).comp (measurable_run_before hs (n+1) 1 le_rfl)
  have hν := probability_moments_pop hs 1 le_rfl
  letI := hν.1
  refine ⟨⟨fun n => (inferInstance : IsProbabilityMeasure (matsLaw 1 (n+1))), ⟨hrow,hpars⟩, fun n => ⟨by omega,le_rfl⟩,
    fun _ => ⟨MeasurableSet.univ,MeasurableSet.univ,Set.Subset.rfl⟩, ?_, ?_, ?_, ?_⟩, hν.2, ?_⟩
  · intro s
    exact ⟨0, ENNReal.zero_ne_top, Eventually.of_forall fun _ => by simp⟩
  · intro n B hB hnull i
    rw [Set.univ_inter, ← Measure.map_apply (hrow n i) hB]
    have he := transferWitness_row_law n (show Fin (n+1) from i)
    exact (congrArg (fun μ : Measure (Row 1) => μ B) he).trans hnull
  · intro g hg hp η hη s
    obtain ⟨C,hC,h⟩ := ((borel_feedback_constant.{0} hconst).2 g hg hp).1 η hη s
    refine ⟨C,hC, Eventually.of_forall fun (z : ℕ) => ?_⟩
    change matsLaw 1 (z+1) (Set.univ ∩
        {W | η ≤ |(avg fun i => g (exactWitness.run (z+1) 1 W i)) -
          ∫ u, g u ∂(exactWitness.pop 1).law|}) ≤ C / ((max 1 (z+1) : ℕ) : ℝ≥0∞)^s
    rw [Set.univ_inter, max_eq_right (by omega : 1 ≤ z+1)]
    simpa [Program.stat, Program.center] using h (z+1) (by omega)
  · intro δ hδ s
    have hsrate := ((borel_feedback_constant.{0} hconst).2 (fun _ => 0) measurable_const (PolyBounded.const 0)).2.1
    obtain ⟨C,hC,h⟩ := hsrate δ hδ s
    refine ⟨C,hC,Eventually.of_forall fun (z : ℕ) => ?_⟩
    have hz := h (z+1) (by omega)
    have hsmall :
        (transferWitness.P z) (Set.univ ∩
          {w | δ < ‖transferWitness.param z w - (exactWitness.pop 1).θ‖}) ≤
        matsLaw 1 (z+1) (exactWitness.run (z+1) 1 ⁻¹' (Set.univ ∩
          {G | δ ≤ ‖exactWitness.evalScalars G - (exactWitness.pop 1).θ‖})) := by
      apply measure_mono
      intro W hW
      refine ⟨Set.mem_univ _, ?_⟩
      change δ ≤ ‖exactWitness.evalScalars (exactWitness.run (z+1) 1 W) - (exactWitness.pop 1).θ‖
      exact le_of_lt (show δ < ‖transferWitness.param z W - (exactWitness.pop 1).θ‖ from hW.2)
    simpa [rateDesign, max_eq_right (by omega : 1 ≤ z+1)] using hsmall.trans hz
  · simpa only [one_mul] using h1_linear
      (h1_parameterFree (measurable_pi_apply (0 : Fin 1))
        ⟨1,1,fun u => by
          rw [← Real.norm_eq_abs, pow_one, one_mul]
          exact (norm_le_pi_norm u 0).trans (le_add_of_nonneg_left zero_le_one)⟩
        (exactWitness.pop 1).law (exactWitness.pop 1).θ)
      (h1_parameter_coord (exactWitness.pop 1).law (exactWitness.pop 1).θ 0) 1 1

end TensorEngine.BorelFeedback
