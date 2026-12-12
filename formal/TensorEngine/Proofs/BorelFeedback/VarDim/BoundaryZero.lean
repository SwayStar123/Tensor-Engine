import TensorEngine.Proofs.BorelFeedback.VarDim.BoundaryLaw
import TensorEngine.Proofs.BorelFeedback.C3Population
import TensorEngine.Proofs.BorelFeedback.H1Projection

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

private lemma osc_on_positive {M L k : ℕ} {P : Program (Fin 2) M L} {p : Scales} (i : Fin k)
    (hi : 0 < P.pivot p i) {f : ℝ → ℝ} (hm : Measurable f) (hb : ∀ x, |f x| ≤ 1) :
    P.zeroOsc p (fun x : Row k × Row L => f (x.1 i)) := by
  have hp : i ∈ P.pos p k := Finset.mem_filter.2 ⟨Finset.mem_univ _,hi⟩
  refine ⟨hm.comp ((measurable_pi_apply i).comp measurable_fst),1,1,0,∅,_,
    ⟨?_,zeroEnvelope _ one_pos,MeasurableSet.empty,measure_empty,?_,?_⟩⟩
  · simp only [Program.embed,hp,ite_true]
    exact hm.comp ((measurable_selected _ _).comp (measurable_fst.comp measurable_fst))
  · intro u v t _
    rw [pow_zero,mul_one]
    exact hb _
  · intros
    simp [Program.embed,hp]

/-- Pull the existing dyadic envelope back along a standard marginal, including a singular copy. -/
private lemma code_standard {k L : ℕ} {μ : Measure (Row k)} (i : Fin k)
    (hl : μ.map (fun u => u i) = standardNormal) (θ : Row L) :
    ∃ d, HCont d μ θ (fun x => independentMoment (x.1 i)) := by
  let U (u : Row k) : Row 1 := fun _ => u i
  have hm : Measurable U := measurable_pi_iff.2 fun _ => measurable_pi_apply i
  have hn (u) : ‖U u‖ ≤ ‖u‖ :=
    (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun _ => norm_le_pi_norm u i
  have hU : μ.map U = standardNormal.map (fun z (_ : Fin 1) => z) := by
    rw [← hl,Measure.map_map (show Measurable (fun z : ℝ => fun _ : Fin 1 => z) from measurable_pi_iff.2 fun _ => measurable_id) (measurable_pi_apply i)]
    rfl
  obtain ⟨r,C,p,N,D,hD⟩ := code_h2b code_oscillation
  have he := hD.envelope.projection hm hn hU
  obtain ⟨A,d,hA⟩ := he.bound
  refine ⟨d,code_borel.comp ((measurable_pi_apply i).comp measurable_fst),r,he.positive,
    max A 1,_,he,?_,?_,U ⁻¹' N,hD.nullMeas.preimage hm,?_,?_⟩
  · intro s hs hs' u
    exact ((hA s hs hs').2 u).2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity))
  · intro u t _
    have hb := code_bounded (u i)
    rw [abs_of_nonneg hb.1]
    exact hb.2.trans (one_le_mul_of_one_le_of_one_le (le_max_right _ _) (one_le_pow₀ (by simp)))
  · rw [← Measure.map_apply hm hD.nullMeas,hU]
    exact hD.null
  · intro s hs hs' u hu v t hv _
    exact hD.osc s hs hs' (U u) hu (U v) 0 ((hn (v-u)).trans hv) (by simpa only [sub_self,norm_zero] using hs.le)

variable {Φ : Row 3 → ℝ} {r : Fin 2 → ℝ}

lemma boundary_valid (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6)
    (hs : (program6A Φ).scalarRegular ((program6A Φ).balanced r) 6) :
    RestrictedHyp (program6A Φ) ((program6A Φ).balanced r) 6 := by
  let P := program6A Φ
  let p := P.balanced r
  have hg := boundary_growth Φ p
  have hx {k d : ℕ} {f : Row k × Row 4 → ℝ} (hk : k ≤ 6)
      (hf : HCont d (P.pop p k).law (P.pop p k).θ f) : P.zeroOsc p f :=
    hf.osc hB hg hk (fun _ _ _ => Set.mem_univ _)
  have hc (k : ℕ) (hk : k ≤ 6) :
      P.zeroOsc p (fun _ : Row k × Row 4 => (1:ℝ)) := hx hk (hcont_const _ _ 1 1)
  have hi {k} (hk : k ≤ 6) (i : Fin k) : P.zeroOsc p (fun x : Row k × Row 4 => x.1 i) := by
    have : IsProbabilityMeasure (P.pop p k).law := population_probability hB hk
    exact hx hk (hcont_coord _ _ i le_rfl)
  have hh (t θ : Row 4) (i : Fin 4) : |t i - θ i| ≤ ‖t-θ‖ := by
    simpa only [Real.norm_eq_abs,Pi.sub_apply] using norm_le_pi_norm (t-θ) i
  refine ⟨hs,?_,?_⟩
  · intro k hk
    interval_cases k
    · exact hc _ (by decide)
    · exact hi (by decide : 1 ≤ 6) 0
    · exact hc _ (by decide)
    · exact hc _ (by decide)
    · let θ := (P.pop p 4).θ
      have hm := polynomial_population hB hg (by decide : 4 ≤ 6)
      have ha := hx (by decide : 4 ≤ 6) (hcont_affine_coord hm θ 1 1
        (g := fun t => max (1/2-t 0) 0) (by fun_prop) (by
          intro t
          refine (abs_max_sub_max_le_abs _ _ _).trans ?_
          rw [sub_sub_sub_cancel_left,abs_sub_comm]
          exact hh _ _ _))
      have hb := hx (by decide : 4 ≤ 6) (hcont_affine_coord hm θ 0 2
        (g := fun t => max (t 0-1/2) 0) (by fun_prop) (by
          intro t
          refine (abs_max_sub_max_le_abs _ _ _).trans ?_
          rw [sub_sub_sub_cancel_right]
          exact hh _ _ _))
      refine ⟨hB.1.1 4 (by decide),?_⟩
      have hh' := oscillation_linear ha.2 hb.2 1 1
      simp only [one_mul,zero_add] at hh'
      exact hh'
    · have h5 := hx (by decide : 5 ≤ 6)
        (hcont_affine_coord (polynomial_population hB hg (by decide : 5 ≤ 6)) _ 0 1
          (g := fun t => 1+t 3) (by fun_prop) (by
            intro t
            rw [add_sub_add_left_eq_sub]
            exact hh _ _ _))
      simp only [zero_add] at h5
      exact h5
  · have hb (x) : |independentMoment x| ≤ 1 := by
      rw [abs_of_nonneg (code_bounded x).1]
      exact (code_bounded x).2
    intro j
    fin_cases j
    · exact hi (by decide : 2 ≤ 6) 1
    · have hp := (boundary_fresh hr hB).2.1
      exact osc_on_positive (P := P) (p := p) (L := 4) (3 : Fin 5)
        (one_pos.trans_eq hp.symm) code_borel hb
    · change P.zeroOsc p (fun x : Row 5 × Row 4 => independentMoment (x.1 4))
      by_cases hh : 0 < P.pivot p 4
      · exact osc_on_positive _ hh code_borel hb
      have hz : P.pivot p 4 = 0 := le_antisymm (le_of_not_gt hh) (integral_nonneg fun _ => sq_nonneg _)
      have hm : (P.pop p 5).law.map (fun u => u 4) = standardNormal := by
        have hscale : fifthScale (boundaryRatio r) = 0 := by
          unfold fifthScale
          rw [← (boundary_fifth hr hB).1,hz,Real.sqrt_zero]
        rw [show (P.pop p 5).law.map (fun u => u 4) = _ from boundary_fifth_law hr hB]
        simp only [hscale,zero_mul,add_zero]
        exact (Measure.map_fst_prod (μ := standardNormal) (ν := standardNormal)).trans
          (by rw [measure_univ,one_smul])
      obtain ⟨d,hd⟩ := code_standard (4 : Fin 5) hm (P.pop p 5).θ
      exact hx (by decide : 5 ≤ 6) hd
    · trivial

lemma boundary_test (q : ℕ ≃ ℚ) (hr : r ∈ ratioBox 2) (hB : (program6A Φ).jointBorel 6)
    (hz : ((program6A Φ).pop ((program6A Φ).balanced r) 6).θ 3 = 0) :
    let P := program6A Φ
    let p := P.balanced r
    P.zeroOsc p (P.classTest 1 (test6A q)) ∧ P.realLimit p 1 (test6A q) = 0 := by
  intro P p
  have hp := boundary_sixth hr hB hz
  obtain ⟨hm,_,_,hn⟩ := baire_target_regular q
  let f (z : ℝ) : ℝ := if z ∈ selectorTarget q then 1 else 0
  have hf : Measurable f := Measurable.ite hm measurable_const measurable_const
  have hb (z) : |f z| ≤ 1 := by unfold f; split <;> norm_num
  refine ⟨osc_on_positive (P := P) (p := p) (5 : Fin 6) hp hf hb,?_⟩
  change (∫ u : Row 6, f (u 5) ∂(P.pop p 6).law) = 0
  refine (integral_congr_ae ?_).trans (integral_zero _ _)
  filter_upwards [population_avoids_null hB (by decide : 5 < 6) hp hm hn] with u hu
  exact ite_eq_right hu

end TensorEngine.BorelFeedback.VarDim
