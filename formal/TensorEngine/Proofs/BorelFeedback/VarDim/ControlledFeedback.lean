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
lemma instance_controlled :
    CtrlHyp controlledWitness 1 rectTest unitScales ∧ (∀ k < 3, controlledWitness.tr k = false) ∧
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
  have ht : P.compHyp p b (P.classTest 1 rectTest) := by
    change P.compHyp p b (fun x : Row 3 × Row 1 => x.1 2)
    refine ⟨(measurable_pi_apply 2).comp measurable_fst,?_⟩
    by_cases h : (2 : Fin 3) ∈ P.pos p 3
    · simp only [Program.embed,h,ite_true]
      exact h1_picked _ _ _ _
    have hd : (2 : Fin 3) ∉ P.deadAt p ∅ 3 := by simp [Program.deadAt]
    have hv : Valid P p (.hybrid ∅ b) 3 := by
      refine ⟨he,fun k hk => compHyp_to_osc (hi.1 k hk),?_⟩
      intro j
      change P.osc p ∅ b (fun x : Row 1 × Row 1 => x.1 0)
      exact compHyp_to_osc (hi.2 j)
    have := hprob 3 le_rfl
    simp only [Program.embed,h,hd,ite_false,show (2 : Fin 3).val = 2 by rfl,hs₂,Finset.sum_singleton]
    exact h1_product (valid_reduced_moments hv le_rfl) (h1_one_add _ _) (h1_picked _ _ _ _)
  refine ⟨ExactHyp.ctrl (P := P) (c := 1) (p := p) (f := rectTest) ⟨b,he,hi,ht⟩,
    fun _ _ => rfl,h0,⟨?_,?_⟩,fun _ => trivial⟩
  · intro k hk
    interval_cases k
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · exact (PolyBounded.const 1).add (polyBounded_eg 2)
  · intro j
    change GlobalPoly (fun x : Row 1 × Row 1 => x.1 0)
    exact polyBounded_eg 0

#print axioms instance_controlled

end TensorEngine.BorelFeedback.VarDim
