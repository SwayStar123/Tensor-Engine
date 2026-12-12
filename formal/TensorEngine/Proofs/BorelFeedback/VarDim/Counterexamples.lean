import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryZero

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

private lemma boundary_profile (j : ℕ) :
    let n := profile6A j
    n ∈ widthBox 2 ∧ minimumRatios n.1 ∈ ratioBox 2 ∧ 1/2 < boundaryRatio (minimumRatios n.1) := by
  intro n
  have hn : n.1 1 ≤ n.1 0 := by
    change j+1+1 ≤ 2*j+2+1
    omega
  have hmin : minDim n.1 = n.1 1 := by
    apply le_antisymm (minDim_le _ _)
    apply Finset.le_inf'
    intro i _
    fin_cases i
    · exact hn
    · exact le_rfl
  have hp : (0:ℝ) < n.1 1 := Nat.cast_pos.2 (n.2 _)
  have he : (n.1 0:ℝ) < 2*(n.1 1:ℝ) := by
    exact_mod_cast (show 2*j+2+1 < 2*(j+1+1) by omega)
  have hb : n ∈ widthBox 2 := by
    intro i
    rw [hmin]
    fin_cases i
    · exact he.le
    · exact le_mul_of_one_le_left hp.le one_le_two
  have h1 : minimumRatios n.1 1 = 1 := by
    rw [minimumRatios,hmin,div_self hp.ne']
  have hr : minimumRatios n.1 ∈ ratioBox 2 := by
    refine ⟨fun i => ?_,1,h1⟩
    rw [minimumRatios]
    have hm : 0 < (minDim n.1 : ℝ) := by
      rw [hmin]
      exact hp
    exact ⟨(one_le_div hm).2 (Nat.cast_le.2 (minDim_le _ _)),(div_le_iff₀ hm).2 (hb _)⟩
  refine ⟨hb,hr,?_⟩
  rw [boundaryRatio,h1,lt_div_iff₀ (zero_lt_one.trans_le (hr.1 0).1)]
  have hh : minimumRatios n.1 0 < 2 := by
    rw [minimumRatios,hmin]
    exact (div_lt_iff₀ hp).2 he
  linarith

private def boundaryScalars (ρ : ℝ) : Row 4 :=
  ![ρ,∫ z, independentMoment z ∂standardNormal,
    ∫ x, independentMoment (x.1+fifthScale ρ*x.2) ∂standardNormal.prod standardNormal,0]

private lemma boundary_scalars_eq {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ}
    (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6)
    (hz : ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    let P := program6A Φ
    (P.pop (P.balanced r) 6).θ = boundaryScalars (boundaryRatio r) := by
  intro P
  let p := P.balanced r
  funext j
  fin_cases j
  · exact (boundary_first hr hB).2.2 6 (by decide)
  · change (P.pop p 6).θ 1 = ∫ z, independentMoment z ∂standardNormal
    rw [windowPopulation_earlier_slot p 1 (show P.time 1 ≤ 5 from le_rfl)]
    refine (windowPopulation_instruction (P := P) p 1 (k := 5) rfl).trans ?_
    change (∫ u : Row 5, independentMoment (u 3) ∂(P.pop p 5).law) = _
    have hl := population_window_restrRow (p := p) hB (by decide : 4 ≤ 5) (by decide : 5 ≤ 6)
    have h3 : (P.pop p 5).law.map (fun u => u 3) = standardNormal := by
      have hh : ((program6A Φ).pop p 4).law.map (fun u => u 3) = standardNormal := boundary_marginal_three hr hB
      rw [← hl,Measure.map_map (measurable_pi_apply 3) (GenX.measurable_restrRow _)] at hh
      exact hh
    rw [← integral_map (measurable_pi_apply (3 : Fin 5)).aemeasurable code_borel.aestronglyMeasurable,h3]
  · change (P.pop p 6).θ 2 =
      ∫ x, independentMoment (x.1+fifthScale (boundaryRatio r)*x.2) ∂standardNormal.prod standardNormal
    rw [windowPopulation_earlier_slot p 2 (show P.time 2 ≤ 5 from le_rfl)]
    refine (windowPopulation_instruction (P := P) p 2 (k := 5) rfl).trans ?_
    change (∫ u : Row 5, independentMoment (u 4) ∂(P.pop p 5).law) = _
    have h4 : (P.pop p 5).law.map (fun u => u 4) = _ := boundary_fifth_law hr hB
    rw [← integral_map (measurable_pi_apply (4 : Fin 5)).aemeasurable code_borel.aestronglyMeasurable,h4,
      integral_map (by fun_prop) code_borel.aestronglyMeasurable]
  · exact hz

private lemma continuous_boundaryScalars :
    ContinuousOn (boundaryScalars ∘ boundaryRatio) (ratioBox 2) := by
  have hr : ContinuousOn boundaryRatio (ratioBox 2) :=
    (continuous_apply _).continuousOn.div (continuous_apply _).continuousOn
      fun _ h => (zero_lt_one.trans_le (h.1 0).1).ne'
  have hf : Continuous fifthScale := by
    unfold fifthScale
    fun_prop
  have hc : Continuous boundaryScalars := by
    apply continuous_pi
    intro i
    fin_cases i
    · exact continuous_id
    · exact continuous_const
    · exact continuous_code_shift.comp hf
    · exact continuous_const
  exact hc.comp_continuousOn hr

/-- Positive population pivots away from the endpoint and continuous scalar/observable centres. -/
lemma boundary_c3_population (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ)
    (h : ∀ r ∈ ratioBox (C := Fin 2) 2,
      (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6 ∧
        ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    let P := program6A Φ
    let f := test6A q
    (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
    ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
    (∀ j, let n := profile6A j
      n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) := by
  intro P f
  have hB : P.jointBorel 6 := by
    have hr : (1 : Fin 2 → ℝ) ∈ ratioBox 2 := ⟨fun _ => ⟨le_rfl,by norm_num⟩,0,rfl⟩
    apply boundary_borel
    have hh := (h 1 hr).1.2 3
    change Measurable (Φ ∘ decoderInput6A) ∧ ContinuousAt (Φ ∘ decoderInput6A)
      (prior (3 : Fin 4) (P.pop (P.balanced 1) 5).θ) at hh
    exact hh.1
  refine ⟨fun r hr => ⟨boundary_valid hr hB (h r hr).1,boundary_test q hr hB (h r hr).2⟩,
    continuous_boundaryScalars.congr (fun r hr => boundary_scalars_eq hr hB (h r hr).2),?_⟩
  intro j n
  obtain ⟨hb,hr,hlt⟩ := boundary_profile j
  let r := minimumRatios n.1
  let p := P.balanced r
  obtain ⟨h0,h1,_⟩ := boundary_first hr hB
  obtain ⟨h2,h3,_⟩ := boundary_fresh hr hB
  have hρ := (boundary_ratio_bounds hr).2
  have h4 := (boundary_fifth hr hB).1
  have h5 := boundary_sixth hr hB (h r hr).2
  have hp (k) (hk : k < 6) : 0 < P.pivot p k := by
    interval_cases k
    · exact h0
    · exact hρ.trans_eq h1.symm
    · exact hρ.trans_eq h2.symm
    · exact one_pos.trans_eq h3.symm
    · exact (mul_pos (sq_pos_of_pos (sub_pos.2 hlt)) hρ).trans_eq h4.symm
    · exact h5
  exact ⟨hb,Set.eq_univ_of_forall (fun _ k hk hz => ((hp k hk).ne' hz).elim)⟩

/-- CE 6A: the moving rank event can be universal on the bad schedule even with continuous zero centre. -/
theorem vardim_counterexample_6A :
    ∃ (P : Program (Fin 2) 3 4) (f : Row 6 × Row 4 → ℝ) (ε : ℝ) (η : ℝ≥0∞),
      0 < ε ∧ 0 < η ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 6 ∧
        P.zeroOsc (P.balanced r) (P.classTest 1 f) ∧ P.realLimit (P.balanced r) 1 f = 0) ∧
      ContinuousOn (fun r => (P.pop (P.balanced r) 6).θ) (ratioBox 2) ∧
      (∀ j, let n := profile6A j
        n ∈ widthBox 2 ∧ P.rankEvent (P.balanced (minimumRatios n.1)) .source n 6 = Set.univ) ∧
      (∀ᶠ j in atTop, let n := profile6A j
        η ≤ matsLaw 3 (Width n) {W | ε ≤ |P.average .source n 1 f W|}) := by
  obtain ⟨q, Φ, _, _, h, ht⟩ := boundary_c3_decoder
  obtain ⟨hp, hc, hr⟩ := boundary_c3_population q Φ h
  exact ⟨program6A Φ, test6A q, 1, 1/3, one_pos, ENNReal.div_pos one_ne_zero (by norm_num), hp, hc, hr, ht⟩

#print axioms vardim_counterexample_6A

end TensorEngine.BorelFeedback.VarDim
