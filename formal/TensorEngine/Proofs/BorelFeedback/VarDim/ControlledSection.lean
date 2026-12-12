import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledPopulation
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope

open Set Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

/-- Average a clipped envelope over all unused classes. The cap comes from the
    section with every unused block set to zero, so it remains controlled everywhere. -/
lemma ctrl_section {d m L : ℕ} {β : Type} [NormedAddCommGroup β] [MeasurableSpace β] [BorelSpace β]
    {ρ : Measure (Row d)} {μ : Measure (Row m)} {ν : Measure β}
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν]
    (e : Row d ≃ᵐ Row m × β) (he : MeasurePreserving e ρ (μ.prod ν))
    (hn : ∀ u, ‖e.symm (u,0)‖ ≤ ‖u‖) {θ : Row L} {F : Row d × Row L → ℝ}
    (h : HCtrl ρ θ F) {G : Row m × Row L → ℝ}
    (hg : ∀ u t, G ((e u).1,t) = F (u,t)) : HCtrl μ θ G := by
  obtain ⟨hm,r,hr,H,hH,hB,D,hD,ht,N,hN,hN₀,ho⟩ := h
  obtain ⟨M,hM,hM₀,hsec⟩ := class_section_null e he hN hN₀
  have heq (u v t) : G (u,t) = F (e.symm (u,v),t) := by simpa using hg (e.symm (u,v)) t
  obtain ⟨B,hBm,hBc,hb⟩ := controlled_majorant (hH.comp (fun u => e.symm (u,0)) hn)
  have hB₀ u := (abs_nonneg _).trans (hb u)
  have hb' (u t) (ht : ‖t-θ‖ ≤ r) : |G (u,t)| ≤ B u := by
    rw [heq u 0]
    exact (hB _ _ ht).trans ((le_abs_self _).trans (hb u))
  let C (δ : ℝ) (x : Row m × β) := min (D δ (e.symm x)) (B x.1+B x.1)
  let E (δ : ℝ) (u : Row m) := ∫ v, C δ (u,v) ∂ν
  have hc (δ) (hp : 0 < δ) (hl : δ ≤ r) : Measurable (C δ) ∧ ∀ x, 0 ≤ C δ x :=
    ⟨((hD δ hp hl).1.comp e.symm.measurable).min ((hBm.add hBm).comp measurable_fst),
      fun x => le_min (((hD δ hp hl).2.2 _).1) (add_nonneg (hB₀ _) (hB₀ _))⟩
  have hi δ (hp : 0 < δ) (hl : δ ≤ r) (u) : Integrable (fun v => C δ (u,v)) ν :=
    (integrable_const (B u+B u)).mono'
      ((hc δ hp hl).1.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable
      (ae_of_all _ fun v => (Real.norm_of_nonneg ((hc δ hp hl).2 _)).trans_le (min_le_right _ _))
  have hs δ (hp : 0 < δ) (hl : δ ≤ r) : Integrable (C δ) (μ.prod ν) :=
    ((MeasurePreserving.symm e he).integrable_comp_of_integrable (hD δ hp hl).2.1).mono'
      (hc δ hp hl).1.aestronglyMeasurable
      (ae_of_all _ fun x => (Real.norm_of_nonneg ((hc δ hp hl).2 _)).trans_le (min_le_left _ _))
  refine ⟨?_,r,hr,_,hBc.add hBc,fun u t ht => (hb' u t ht).trans (le_add_of_nonneg_right (hB₀ _)),
    E,?_,?_,M,hM,hM₀,?_⟩
  · rw [show G = fun x => F (e.symm (x.1,0),x.2) from funext fun _ => heq _ _ _]
    exact hm.comp ((e.symm.measurable.comp (measurable_fst.prodMk measurable_const)).prodMk measurable_snd)
  · intro δ hp hl
    refine ⟨((hc δ hp hl).1.stronglyMeasurable.integral_prod_right').measurable,
      (hs δ hp hl).integral_prod_left,fun u =>
      ⟨integral_nonneg (fun _ => (hc δ hp hl).2 _),?_⟩⟩
    exact (integral_mono (hi δ hp hl u) (integrable_const (B u+B u)) (fun _ => min_le_right _ _)).trans_eq
      (by simp)
  · have hδ : ∀ᶠ δ in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < δ ∧ δ ≤ r :=
      eventually_mem_nhdsWithin.and (nhdsWithin_le_nhds (Iic_mem_nhds hr))
    refine squeeze_zero' (hδ.mono fun δ hδ => integral_nonneg fun _ =>
      integral_nonneg fun _ => (hc δ hδ.1 hδ.2).2 _) ?_ ht
    filter_upwards [hδ] with δ hδ
    unfold E
    rw [← integral_prod (C δ) (hs δ hδ.1 hδ.2)]
    have hi := (MeasurePreserving.symm e he).integrable_comp_of_integrable (hD δ hδ.1 hδ.2).2.1
    refine (integral_mono (hs δ hδ.1 hδ.2) hi (fun _ => min_le_left _ _)).trans_eq ?_
    have he' := integral_map (μ := μ.prod ν) e.symm.measurable.aemeasurable
      (hD δ hδ.1 hδ.2).1.aestronglyMeasurable
    rw [(MeasurePreserving.symm e he).map_eq] at he'
    exact he'.symm
  · intro δ hp hl u hu t ht
    have hh := integral_mono_ae (integrable_const (μ := ν) |G (u,t)-G (u,θ)|)
      (hi δ hp hl u) (by
        filter_upwards [hsec u hu] with v hv
        refine le_min ?_ ((abs_sub _ _).trans (add_le_add (hb' _ _ (ht.trans hl))
          (hb' _ _ (by simpa using hr.le))))
        rw [heq u v t,heq u v θ]
        exact ho δ hp hl _ hv _ ht)
    simpa only [integral_const,probReal_univ,one_smul] using hh

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L}

def ctrlClassTest (P : Program C M L) (b : Coefficients L) (c : C)
    (f : Row k × Row L → ℝ)
    (x : Row (Fintype.card ↑(classPos P unitScales k c)) × Row L) :=
  f (classEmbed P unitScales ∅ b k c x.1 0 x.2,x.2)

lemma ctrlClassTest_pack (c : C) (f : Row k × Row L → ℝ)
    (u : Row (Fintype.card ↑(P.pos unitScales k))) (t : Row L) :
    ctrlClassTest P b c f (classPack P (P.pos unitScales k) u c,t) =
      P.classTest c f (P.embed unitScales ∅ b k t u 0,t) := by
  have he := classEmbed_pack (P := P) (p := unitScales) (b := b) (dead := ∅) c u 0 t
  rw [show classPack P (P.deadAt unitScales ∅ k) 0 c = 0 from map_zero _] at he
  dsimp only [ctrlClassTest,Program.classTest]
  exact congrArg (fun z => f (z,t)) he

lemma CtrlData.section_test (h : CtrlData P b K) (hk : k ≤ K) (c : C)
    {f : Row k × Row L → ℝ} (hf : CtrlTest P b (P.classTest c f)) :
    HCtrl (classPosLaw P unitScales k c) (P.pop unitScales k).θ (ctrlClassTest P b c f) := by
  letI : IsProbabilityMeasure (P.pop unitScales k).law := population_probability h.borel hk
  letI (a : C) : IsProbabilityMeasure (classPosLaw P unitScales k a) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  refine ctrl_section (μ := classPosLaw P unitScales k c)
    (ν := Measure.pi fun j : {a // a ≠ c} => classPosLaw P unitScales k j.val) (classSlice P (P.pos unitScales k) c) (classSlice_preserving h.borel hk c)
    (extendClass_norm_le _ _) hf.2 ?_
  intro u t
  exact (congrArg (fun z => ctrlClassTest P b c f (z,t)) (classSlice_fst (P := P) (P.pos unitScales k) c u)).trans
    (ctrlClassTest_pack c f u t)

end TensorEngine.BorelFeedback.VarDim
