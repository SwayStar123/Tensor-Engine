import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledPopulation
import TensorEngine.Proofs.Programs.Measurable.WitnessCtrl
import TensorEngine.Proofs.BorelFeedback.G4
import TensorEngine.Proofs.BorelFeedback.VarDim.Generalizations
import TensorEngine.Proofs.BorelFeedback.VarDim.RectangularFeedback

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
/-- The forward variant multiplies the third constant vector by a feedback scalar. -/
def controlledWitness : Program (Fin 2) 1 1 :=
  {rectWitness with toProgram := {rectWitness.toProgram with
    tr := fun _ => false
    φ := fun k x => if h : 2 ≤ k then 1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩ else 1}}

lemma ExactHyp.ctrl {C : Type} [DecidableEq C] [Fintype C] [Nonempty C] {M L K : ℕ}
    {P : Program C M L} {p : Scales} {c : C} {f : Row K × Row L → ℝ}
    (h : ExactHyp P p K c f) : CtrlHyp P c f p := by
  obtain ⟨b,he,hi,ht⟩ := h
  refine ⟨b,he,⟨fun k hk => ⟨(hi.1 k hk).1,hctrl_of_h1 (hi.1 k hk).2⟩,?_⟩,
    ht.1,hctrl_of_h1 ht.2⟩
  intro j
  have hh := hi.2 j
  cases hj : P.scalar j with
  | map => trivial
  | moment ψ =>
    rw [hj] at hh
    exact ⟨hh.1,hctrl_of_h1 hh.2⟩

private lemma h1_picked {k L : ℕ} (S : Finset (Fin k)) (i : ℕ)
    (μ : Measure (Row (Fintype.card ↑S))) (θ : Row L) :
    H1 μ θ (fun x => picked S x.1 i) := by
  refine h1_parameterFree (F := fun u => picked S u i) ?_ ⟨1,1,fun u => ?_⟩ μ θ
  · unfold picked
    split_ifs <;> fun_prop
  · rw [← Real.norm_eq_abs,pow_one,one_mul]
    exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left zero_le_one)

private lemma h1_one_add {k : ℕ} (μ : Measure (Row k)) [IsProbabilityMeasure μ] (θ : Row 1) :
    H1 μ θ (fun x => 1+x.2 0) := by
  simpa only [one_mul] using h1_linear (h1_const μ θ 1) (h1_parameter_coord μ θ 0) 1 1

set_option maxHeartbeats 1200000 in
/-- The forward controlled instance has scalar feedback rather than just a frozen Gaussian column. -/
private lemma controlled_energy :
    CtrlHyp controlledWitness 1 (energyRead (2 : Fin 3)) unitScales ∧ (∀ k < 3, controlledWitness.tr k = false) ∧
    0 < controlledWitness.pivot unitScales 0 ∧ controlledWitness.globalPoly 3 := by
  let P := controlledWitness
  let p := unitScales
  let b : Coefficients 1 := fun k t _ => if k = 2 then 1+t 0 else 1
  have hB : P.jointBorel 3 := by
    refine ⟨⟨?_,?_⟩,fun _ => trivial⟩
    · intro k hk
      interval_cases k
      · exact measurable_const
      · exact measurable_const
      · change Measurable (fun x : Row 2 × Row 1 => 1+x.2 0)
        fun_prop
    · intro j
      change Measurable (fun x : Row 1 × Row 1 => x.1 0)
      fun_prop
  have hg (k : ℕ) (hk : k < 3) : PolyBounded (P.freeze p k) := by
    interval_cases k
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · exact PolyBounded.const (1+(P.pop p 2).θ 0)
  have hprob (k : ℕ) (hk : k ≤ 3) : IsProbabilityMeasure (P.reducedLaw p k) := by
    have : IsProbabilityMeasure (P.pop p k).law := population_probability hB hk
    have hm : Measurable (pick (P.pos p k)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    exact (Measure.isProbabilityMeasure_map_iff hm.aemeasurable).2 inferInstance
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 3)
  obtain ⟨h0,h1,hs,_⟩ := repeat_unit P p rfl rfl rfl (fun _ => rfl) (fun _ => rfl)
  have hs₂ : P.keep p 2 (cls P.mat P.tr 2) = {0} := by
    ext j
    rw [mem_keep_iff_positive hB hg (by decide : 2 < 3),Finset.mem_singleton]
    constructor
    · rintro ⟨hj,_,hp⟩
      interval_cases j
      · rfl
      · exact (hp.ne' h1).elim
    · rintro rfl
      exact ⟨by decide,rfl,h0⟩
  have he : ExactCore P p 3 ∅ b := by
    refine ⟨⟨fun _ => (by decide : 1 ≤ 3),fun _ => trivial⟩,?_,?_,
      fun _ h => h.elim,fun _ h => h.elim,?_⟩
    · intro k _ t t' ht
      funext a
      by_cases hk : k = 2
      · subst k
        simp only [b,ht 0 (by decide : 1 ≤ 2)]
      · simp [b,hk]
    · intro k _ a
      unfold b
      split_ifs <;> fun_prop
    · intro k hk hz _
      refine ⟨1,one_pos,∅,MeasurableSet.empty,measure_empty,⟨1,fun _ => one_ne_zero,rfl⟩,?_⟩
      intro u _ v t _
      dsimp only
      interval_cases k
      · exact (h0.ne' hz).elim
      · rw [hs,Finset.sum_singleton]
        exact (one_mul (1 : ℝ)).symm
      · rw [hs₂,Finset.sum_singleton]
        exact (mul_one (1+t 0)).symm
  have hi : P.integrands (fun _ => P.compHyp p b) 3 := by
    refine ⟨fun k hk => ⟨hB.1.1 k hk,?_⟩,?_⟩
    · interval_cases k
      · exact h1_const _ _ 1
      · exact h1_const _ _ 1
      · have := hprob 2 (by decide)
        exact h1_one_add _ _
    · intro j
      change P.compHyp p b (fun x : Row 1 × Row 1 => x.1 0)
      refine ⟨(measurable_pi_apply 0).comp measurable_fst,?_⟩
      have hp : (0 : Fin 1) ∈ P.pos p 1 := Finset.mem_filter.2 ⟨Finset.mem_univ _,h0⟩
      simp only [Program.embed,hp,ite_true]
      exact h1_picked _ _ _ _
  have hv : Valid P p (.hybrid ∅ b) 3 := by
    refine ⟨he,fun k hk => compHyp_to_osc (hi.1 k hk),?_⟩
    intro j
    change P.osc p ∅ b (fun x : Row 1 × Row 1 => x.1 0)
    exact compHyp_to_osc (hi.2 j)
  have ht : P.compHyp p b (P.classTest 1 rectTest) := by
    change P.compHyp p b (fun x : Row 3 × Row 1 => x.1 2)
    refine ⟨(measurable_pi_apply 2).comp measurable_fst,?_⟩
    by_cases h : (2 : Fin 3) ∈ P.pos p 3
    · simp only [Program.embed,h,ite_true]
      exact h1_picked _ _ _ _
    have hd : (2 : Fin 3) ∉ P.deadAt p ∅ 3 := by simp [Program.deadAt]
    have := hprob 3 le_rfl
    simp only [Program.embed,h,hd,ite_false,show (2 : Fin 3).val = 2 by rfl,hs₂,Finset.sum_singleton]
    exact h1_product (valid_reduced_moments hv le_rfl) (h1_one_add _ _) (h1_picked _ _ _ _)
  have hegy : P.compHyp p b (P.classTest 1 (energyRead (2 : Fin 3))) := by
    refine ⟨measurable_const.add (ht.1.pow_const 2),?_⟩
    simpa only [Program.classTest,energyRead,rectTest,one_mul,sq] using h1_linear (h1_const _ _ 1)
      (h1_product (valid_reduced_moments hv le_rfl) ht.2 ht.2) 1 1
  refine ⟨ExactHyp.ctrl (P := P) (c := 1) (p := p) (f := energyRead (2 : Fin 3)) ⟨b,he,hi,hegy⟩,
    fun _ _ => rfl,h0,⟨?_,?_⟩,fun _ => trivial⟩
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · exact (PolyBounded.const 1).add (polyBounded_eg 2)
  · intro j
    change GlobalPoly (fun x : Row 1 × Row 1 => x.1 0)
    exact polyBounded_eg 0

/-- Weight the feedback-dependent third column by the exponential of the first. -/
def controlledRead (x : Row 3 × Row 1) : ℝ := Real.exp |x.1 0| * (1 + x.1 2 ^ 2)

private lemma exp_coordinate {k : ℕ} (i : Fin k) (μ : Measure (Row k)) (θ : Row 1) :
    HCtrl μ θ (fun x => Real.exp |x.1 i|) := by
  refine ⟨(measurable_exp_abs i).comp measurable_fst,1,one_pos,_,controlled_exp_abs i,
    fun u _ _ => (abs_of_pos (Real.exp_pos _)).le,fun _ _ => 0,?_,?_,
    ∅,MeasurableSet.empty,measure_empty,?_⟩
  · exact fun _ _ _ => ⟨measurable_const,integrable_zero _ _ _,fun _ => ⟨le_rfl,(Real.exp_pos _).le⟩⟩
  · simp
  · intros
    simp

private lemma exp_le_read (u : Row 3) (t : Row 1) :
    Real.exp |u 0| ≤ controlledRead (u,t) :=
  le_mul_of_one_le_right (Real.exp_pos _).le (le_add_of_nonneg_right (sq_nonneg _))

/-- The test is genuinely superpolynomial and has a strictly positive finite population mean. -/
lemma instance_controlled :
    CtrlHyp controlledWitness 1 controlledRead unitScales ∧
    (∀ k < 3, controlledWitness.tr k = false) ∧
    0 < controlledWitness.pivot unitScales 0 ∧ controlledWitness.globalPoly 3 ∧
    (∀ t : Row 1, ¬ PolyBounded (fun u : Row 3 => controlledRead (u,t))) ∧
    1 ≤ controlledWitness.realLimit unitScales 1 controlledRead := by
  let P := controlledWitness
  obtain ⟨⟨b,he,hi,ht⟩,hf,hp,hg⟩ := controlled_energy
  have hc : CtrlData P b 3 := ⟨he,hi,fun _ _ _ _ _ => rfl⟩
  have hm : Measurable (fun u : Row 3 => controlledRead (u,0)) := by
    unfold controlledRead
    fun_prop
  refine ⟨⟨b,he,hi,?_,?_⟩,hf,hp,hg,?_,?_⟩
  · exact hm.comp measurable_fst
  · have hpos : (0 : Fin 3) ∈ P.pos unitScales 3 := Finset.mem_filter.2 ⟨Finset.mem_univ _,hp⟩
    let j := Fintype.equivFin ↑(P.pos unitScales 3) ⟨0,hpos⟩
    have hex : HCtrl (P.reducedLaw unitScales 3) (P.pop unitScales 3).θ
        (fun x => Real.exp |P.embed unitScales ∅ b 3 x.2 x.1 0 0|) := by
      simp only [Program.embed,hpos,ite_true]
      simpa [picked,j,hpos] using exp_coordinate j (P.reducedLaw unitScales 3) (P.pop unitScales 3).θ
    exact hex.mul ht.2 (hc.reduced le_rfl)
  · rintro t ⟨A,p,h⟩
    apply not_polyBounded_exp_abs (k := 3) 0
    refine ⟨A,p,fun u => ?_⟩
    rw [abs_of_pos (Real.exp_pos _)]
    exact (exp_le_read u t).trans ((le_abs_self _).trans (h u))
  · have : IsProbabilityMeasure (P.pop unitScales 3).law := population_probability hc.borel le_rfl
    have hcoord : Controlled (fun u : Row 3 => u 2) := controlled_norm.of_abs_le fun u =>
      (norm_le_pi_norm u 2).trans (le_abs_self _)
    have hctrl : Controlled (fun u : Row 3 => controlledRead (u,0)) := by
      simp only [controlledRead, sq]
      exact (controlled_exp_abs 0).mul ((controlled_const 1).add (hcoord.mul hcoord))
    have hi' := hc.moments le_rfl _ hm hctrl
    change 1 ≤ ∫ u, controlledRead (u,0) ∂(P.pop unitScales 3).law
    simpa using integral_mono (integrable_const (1 : ℝ)) hi'
      (fun u => (Real.one_le_exp (abs_nonneg (u 0))).trans (exp_le_read u 0))

end TensorEngine.BorelFeedback.VarDim
