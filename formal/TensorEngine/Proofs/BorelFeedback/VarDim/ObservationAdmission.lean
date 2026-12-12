import TensorEngine.Proofs.BorelFeedback.VarDim.ModeEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowModulus

open Set Filter MeasureTheory
open scoped Topology Classical ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {d e L k : ℕ} {ν : Measure (Row d)} {A : Row d →L[ℝ] Row e}
  {θ : Row L} {Y : (Row d × Row e) × Row L → Row k}

/-- Combine the coordinate envelopes, keeping a single exceptional set. -/
private lemma joint_envelope (h : ∀ i, H2b ν A θ (fun x => Y x i)) (s : Finset (Fin k)) :
    ∃ r₀ D, Envelope ν r₀ D ∧ ∃ N, MeasurableSet N ∧ ν N = 0 ∧
      ∀ r, 0 < r → r ≤ r₀ → ∀ u ∉ N, ∀ v t, ‖v-A u‖ ≤ r → ‖t-θ‖ ≤ r →
        ∀ i ∈ s, |Y ((u,v),t) i - Y ((u,A u),θ) i| ≤ D r u := by
  induction s using Finset.induction_on with
  | empty =>
    exact ⟨1,_,zeroEnvelope ν one_pos,∅,MeasurableSet.empty,measure_empty,
      fun _ _ _ _ _ _ _ _ _ _ hi => (Finset.notMem_empty _ hi).elim⟩
  | @insert i s hi ih =>
    obtain ⟨r,D,hD,N,hN,hN₀,hS⟩ := ih
    obtain ⟨q,_,_,M,E,H⟩ := h i
    refine ⟨min r q,fun ρ u => D ρ u + E ρ u,?_,N ∪ M,hN.union H.nullMeas,
      measure_union_null hN₀ H.null,?_⟩
    · simpa only [abs_one,one_mul] using envelope_linear hD H.envelope 1 1
    intro ρ hp hr u hu v t hv ht j hj
    obtain ⟨hr,hq⟩ := le_min_iff.mp hr
    rcases Finset.mem_insert.1 hj with rfl | hj
    · obtain ⟨_,_,hd⟩ := hD.bound
      exact (H.osc ρ hp hq u (fun hm => hu (Or.inr hm)) v t hv ht).trans
        (le_add_of_nonneg_left ((hd ρ hp hr).2 u).1)
    · obtain ⟨_,_,he⟩ := H.envelope.bound
      exact (hS ρ hp hr u (fun hn => hu (Or.inl hn)) v t hv ht j hj).trans
        (le_add_of_nonneg_right ((he ρ hp hq).2 u).1)

/-- A bounded continuous test preserves mean oscillation, without a uniform continuity assumption. -/
lemma oscillation_comp_bounded [IsProbabilityMeasure ν] (hν : PolyMoments ν)
    (h : ∀ i, H2b ν A θ (fun x => Y x i)) {g : Row k → ℝ}
    (hg : Continuous g) {B : ℝ} (hb : ∀ x, |g x| ≤ B) :
    H2b ν A θ (fun x => g (Y x)) := by
  have hY : Measurable Y := measurable_pi_iff.2 fun i => by
    obtain ⟨_,_,_,_,_,hi⟩ := h i
    exact hi.measurable
  let y (u : Row d) := Y ((u,A u),θ)
  have hy : Measurable y := hY.comp ((measurable_id.prodMk A.continuous.measurable).prodMk measurable_const)
  obtain ⟨δ,D,hD,N,hN,hN₀,hO⟩ := joint_envelope h Finset.univ
  obtain ⟨_,_,hDb⟩ := hD.bound
  let W (r : ℝ) (u : Row d) := windowModulus g (r,y u)
  have hw (r : ℝ) (hr : 0 < r) (u : Row d) : 0 ≤ W r u ∧ W r u ≤ B+B := by
    refine ⟨(abs_nonneg _).trans (le_windowModulus hg hr
      (show ‖y u-y u‖ ≤ r by simpa using hr.le)),windowModulus_le _ hr ?_⟩
    exact fun z _ => (abs_sub _ _).trans (add_le_add (hb _) (hb _))
  have hW : Envelope ν 1 W := by
    refine envelope_of_limit (d := 0) (A := B+B) hν
      (fun r => (continuous_windowModulus hg).measurable.comp (measurable_const.prodMk hy))
      (fun r hr _ u => by simpa only [pow_zero,mul_one] using hw r hr u) ?_
    apply ae_of_all
    intro u
    have hc : Continuous (fun r : ℝ => W r u) :=
      (continuous_windowModulus hg).comp (continuous_id.prodMk continuous_const)
    simpa only [W,windowModulus_zero] using
      (hc.continuousAt (x := 0)).tendsto.mono_left
        (nhdsWithin_le_nhds (s := Set.Ioi (0 : ℝ)))
  let E (r : ℝ) (u : Row d) := W (r + D r u) u
  have hE (r : ℝ) (hr : 0 < r) (hδ : r ≤ δ) : Measurable (E r) ∧
      ∀ u, 0 ≤ E r u ∧ E r u ≤ B+B := by
    refine ⟨(continuous_windowModulus hg).measurable.comp
      ((measurable_const.add (hDb r hr hδ).1).prodMk hy),fun u => ?_⟩
    exact hw _ (add_pos_of_pos_of_nonneg hr ((hDb r hr hδ).2 u).1) u
  have hI (r : ℝ) (hr : 0 < r) (hδ : r ≤ δ) : Integrable (E r) ν :=
    (integrable_const (B+B)).mono' (hE r hr hδ).1.aestronglyMeasurable
      (ae_of_all _ fun u => (Real.norm_of_nonneg ((hE r hr hδ).2 u).1).trans_le ((hE r hr hδ).2 u).2)
  refine ⟨δ,B,0,N,E,⟨hg.measurable.comp hY,⟨hD.positive,⟨B+B,0,fun r hr hδ => ?_⟩,
    hI,?_⟩,hN,hN₀,?_,?_⟩⟩
  · simpa only [pow_zero,mul_one] using hE r hr hδ
  · have hs : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r ∧ r ≤ δ :=
      eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hD.positive))
    refine tendsto_order.2 ⟨fun b hb' => hs.mono fun r hr =>
      hb'.trans_le (integral_nonneg (fun u => ((hE r hr.1 hr.2).2 u).1)),?_⟩
    intro ε hε
    have hsmall : ∀ᶠ r : ℝ in 𝓝[Set.Ioi 0] 0, 0 < r ∧ r ≤ 1 :=
      eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds one_pos))
    obtain ⟨a,⟨ha,ha'⟩,hmean⟩ := (hsmall.and
      (hW.vanishes.eventually (gt_mem_nhds (half_pos hε)))).exists
    let C₀ := (B+B)/a
    have hB : 0 ≤ B := (abs_nonneg _).trans (hb 0)
    have hC : 0 ≤ C₀ := div_nonneg (by positivity) ha.le
    have ht : Tendsto (fun r => C₀ * (r + ∫ u, D r u ∂ν)) (𝓝[Set.Ioi 0] 0) (𝓝 0) := by
      simpa only [id_eq,add_zero,mul_zero] using ((tendsto_id.mono_left nhdsWithin_le_nhds).add
        hD.vanishes).const_mul C₀
    filter_upwards [hs,ht.eventually (gt_mem_nhds (half_pos hε))] with r hr hsmall'
    have hRI : Integrable (fun u => r+D r u) ν :=
      (integrable_const r).add (hD.integrable r hr.1 hr.2)
    have hbound (u) : E r u ≤ W a u + C₀*(r+D r u) := by
      have hp := add_pos_of_pos_of_nonneg hr.1 ((hDb r hr.1 hr.2).2 u).1
      by_cases he : r+D r u ≤ a
      · apply le_trans _ (le_add_of_nonneg_right (mul_nonneg hC hp.le))
        exact windowModulus_le g hp (fun v hv => le_windowModulus hg ha (hv.trans he))
      · apply le_trans ((hE r hr.1 hr.2).2 u).2
        apply le_trans _ (le_add_of_nonneg_left (hw a ha u).1)
        exact (div_mul_cancel₀ (B+B) ha.ne').symm.trans_le
          (mul_le_mul_of_nonneg_left (le_of_not_ge he) hC)
    refine lt_of_le_of_lt (integral_mono (hI r hr.1 hr.2)
      ((hW.integrable a ha ha').add (hRI.const_mul C₀)) hbound) ?_
    simp only [Pi.add_apply,integral_add (hW.integrable a ha ha') (hRI.const_mul C₀),
      integral_const_mul,integral_add (integrable_const r) (hD.integrable r hr.1 hr.2),
      integral_const,probReal_univ,one_smul]
    exact (add_lt_add hmean hsmall').trans_eq (add_halves ε)
  · intro u v t _
    simpa only [pow_zero,mul_one] using hb (Y ((u,v),t))
  · intro r hr hrδ u hu v t hv ht
    have hd := ((hDb r hr hrδ).2 u).1
    refine le_windowModulus hg (add_pos_of_pos_of_nonneg hr hd) ?_
    apply le_trans _ (le_add_of_nonneg_left hr.le)
    exact (pi_norm_le_iff_of_nonneg hd).2 fun i => by
      simpa only [Pi.sub_apply,Real.norm_eq_abs,y] using hO r hr hrδ u hu v t hv ht i (Finset.mem_univ _)

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M : ℕ}
    {P : Program C M L} {p : Scales} {c : C} {f : Row k × Row L → ℝ}

/-- After exact/dead reconstruction every bounded continuous class observation is admitted. -/
lemma hybrid_class_observation (h : HybridHyp P p k c f) (b : C)
    {g : Row k → ℝ} (hg : Continuous g) {B : ℝ} (hb : ∀ x, |g x| ≤ B) :
    HybridHyp P p k b (g ∘ Prod.fst) := by
  obtain ⟨dead,a,hc,hi,_⟩ := h
  have hv : Valid P p (.hybrid dead a) k := ⟨hc,hi⟩
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability (valid_jointBorel hv) le_rfl
  letI : IsProbabilityMeasure (P.reducedLaw p k) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  refine ⟨dead,a,hc,hi,hg.measurable.comp ((measurable_mask b).comp measurable_fst),?_⟩
  exact oscillation_comp_bounded (Y := fun x => P.mask b (P.embed p dead a k x.2 x.1.1 x.1.2))
    (valid_reduced_moments hv le_rfl) (fun i => (embedded_class_osc hv b i).2) hg hb

end TensorEngine.BorelFeedback.VarDim
