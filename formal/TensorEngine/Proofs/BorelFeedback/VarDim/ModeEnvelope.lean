import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactWindowContinuity
import TensorEngine.Proofs.BorelFeedback.VarDim.OscillationNorm

open Finset Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

private lemma osc_coordinate {d e L k : ℕ} {ν : Measure (Row d)} [IsProbabilityMeasure ν]
    {θ : Row L} {A : Row d →L[ℝ] Row e}
    (S : Finset (Fin k)) (i : ℕ)
    (g : Row d × Row e → Row (Fintype.card ↑S)) (hm : Measurable g)
    (hb : ∀ u v, ‖g (u,v)‖ ≤ ‖u‖ + ‖v‖)
    (hd : ∀ u v w, ‖g (u,v) - g (u,w)‖ ≤ ‖v-w‖) :
    H2b ν A θ (fun x => picked S (g x.1) i) := by
  unfold picked
  split_ifs with hi hS
  · let j := Fintype.equivFin ↑S ⟨⟨i,hi⟩,hS⟩
    refine ⟨1,1,1,∅,fun r _ => r,⟨(measurable_pi_apply j).comp (hm.comp measurable_fst),
      ⟨one_pos,⟨1,0,fun r hr h => ⟨measurable_const,fun _ => by simpa using And.intro hr.le h⟩⟩,
        fun r _ _ => integrable_const r,?_⟩,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
    · simp only [integral_const,probReal_univ,one_smul]
      exact tendsto_id.mono_left nhdsWithin_le_nhds
    · intro u v t _
      rw [pow_one,one_mul,add_assoc]
      exact (show |g (u,v) j| ≤ ‖g (u,v)‖ from norm_le_pi_norm (g (u,v)) j).trans
        ((hb u v).trans (le_add_of_nonneg_left zero_le_one))
    · intro r hr hr' u _ v t hv _
      simpa only [Pi.sub_apply,Real.norm_eq_abs] using
        (norm_le_pi_norm (g (u,v) - g (u,A u)) j).trans ((hd u v (A u)).trans hv)
  · exact oscillation_const A 0
  · exact oscillation_const A 0

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
  {P : Program C M L} {p : Scales} {dead : Set ℕ} {b : Coefficients L}

/-- The exact coefficients at earlier steps see only their causal prefix of the final parameters. -/
private lemma exact_final_continuous (h : Valid P p (.hybrid dead b) K)
    {k : ℕ} (hk : k < K) (hz : P.pivot p k = 0) (hd : k ∉ dead)
    {a : ℕ} (ha : a ∈ P.keep p k (cls P.mat P.tr k)) :
    ContinuousAt (fun t => b k t a) (P.pop p K).θ := by
  have hc := continuous_window_coeff h hk hz hd a ha
  have he (t : Row L) : b k (clipScalars P.toProgram k t) = b k t :=
    h.1.causal k hk _ _ (fun j hj => by simp only [clipScalars,ite_true,hj])
  rw [← population_clipScalars p hk.le] at hc
  simpa only [Function.comp_def,he] using
    hc.comp ((continuous_clipScalars P.toProgram k).continuousAt (x := (P.pop p K).θ))

/-- The masked reconstructed row is admitted coordinatewise, including arbitrary dead slots. -/
lemma embedded_class_osc (h : Valid P p (.hybrid dead b) K) (c : C) (i : Fin K) :
    P.osc p dead b (fun x : Row K × Row L => P.mask c x.1 i) := by
  letI : IsProbabilityMeasure (P.pop p K).law := population_probability (valid_jointBorel h) le_rfl
  letI : IsProbabilityMeasure (P.reducedLaw p K) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  refine ⟨(measurable_pi_apply i).comp ((measurable_mask c).comp measurable_fst),?_⟩
  let J := P.pos p K
  let Z := P.deadAt p dead K
  let A := P.surrogate p dead K
  let θ := (P.pop p K).θ
  have hpos (j : ℕ) : H2b (P.reducedLaw p K) A θ (fun x => picked J x.1.1 j) :=
    osc_coordinate J j Prod.fst measurable_fst (fun _ _ => le_add_of_nonneg_right (norm_nonneg _))
      (fun u v w => by simp)
  have hdead : H2b (P.reducedLaw p K) A θ (fun x => picked Z x.1.2 i) :=
    osc_coordinate Z i Prod.snd measurable_snd (fun _ _ => le_add_of_nonneg_left (norm_nonneg _))
      (fun _ _ _ => le_rfl)
  by_cases hc : P.outputClass i = c
  · simp only [Program.mask,ite_true,hc,Program.embed, rebuildRow]
    by_cases hi : i ∈ P.pos p K
    · simp only [hi,ite_true]
      exact hpos i
    simp only [hi,ite_false]
    by_cases hi' : i ∈ P.deadAt p dead K
    · simp only [hi',ite_true]
      exact hdead
    simp only [hi',ite_false]
    have hz : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun h => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,h⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have hd : i.val ∉ dead := fun h => hi' (Finset.mem_filter.2 ⟨Finset.mem_univ _,hz,h⟩)
    exact oscillation_sum _ (fun j x => b i x.2 j * picked J x.1.1 j) (fun j hj =>
      oscillation_product (valid_reduced_moments h le_rfl)
        (oscillation_parameter (h.1.borel i i.isLt j) (exact_final_continuous h i.isLt hz hd hj)) (hpos j))
  · simp only [Program.mask,hc,ite_false]
    exact oscillation_const A 0

/-- All envelope powers are admitted even if the partition changes with the profile. -/
lemma hybrid_envelope_power (P : Program C M L) (c : C) (f : Row K × Row L → ℝ)
    {p : Scales} {a : C} (h : HybridHyp P p K a f) (q : ℕ) :
    HybridHyp P p K c (fun x => (1 + ‖x.1‖ + ‖x.2‖) ^ q) := by
  obtain ⟨dead,b,he,hi,_⟩ := h
  have hv : Valid P p (.hybrid dead b) K := ⟨he,hi⟩
  letI : IsProbabilityMeasure (P.pop p K).law := population_probability (valid_jointBorel hv) le_rfl
  letI : IsProbabilityMeasure (P.reducedLaw p K) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  refine ⟨dead,b,he,hi,?_,?_⟩
  · exact ((measurable_const.add ((measurable_mask c).comp measurable_fst).norm).add
      measurable_snd.norm).pow_const _
  · apply oscillation_pow (valid_reduced_moments hv le_rfl)
    apply oscillation_add
    · apply oscillation_add (oscillation_const _ 1)
      apply oscillation_norm
      intro i
      exact (embedded_class_osc hv c i).2
    · exact oscillation_parameter measurable_norm continuous_norm.continuousAt

end TensorEngine.BorelFeedback.VarDim
