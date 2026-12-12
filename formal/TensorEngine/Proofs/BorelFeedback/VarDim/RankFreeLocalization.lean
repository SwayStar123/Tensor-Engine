import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeWindowCutoff

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales}

/-- Select each output coordinate from its own block. Every input block may be
    written in the ambient row type; its unused entries are ignored. -/
def fuseWindowClass (P : Program C M L) (c : C) (u : Row k × ({b // b ≠ c} → Row k)) : Row k :=
  fun i => if hc : P.outputClass i = c then u.1 i else u.2 ⟨P.outputClass i,hc⟩ i

lemma measurable_fuseWindowClass (c : C) : Measurable (fuseWindowClass (k := k) P c) := by
  apply measurable_pi_iff.2
  intro i
  by_cases hi : P.outputClass i = c
  · simp only [fuseWindowClass,dite_eq_left hi]
    exact (measurable_pi_apply i).comp
      (measurable_fst (α := Row k) (β := {b // b ≠ c} → Row k))
  · simp only [fuseWindowClass,dite_eq_right hi]
    exact (measurable_pi_apply i).comp
      ((measurable_pi_apply (⟨P.outputClass i,hi⟩ : {b // b ≠ c})).comp measurable_snd)

lemma norm_fuseWindowClass (c : C) (u : Row k) (v : {b // b ≠ c} → Row k) :
    ‖fuseWindowClass P c (u,v)‖ ≤ max ‖u‖ ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg ((norm_nonneg u).trans (le_max_left _ _))).2 fun i => ?_
  by_cases hi : P.outputClass i = c
  · simpa only [fuseWindowClass,dite_eq_left hi] using (norm_le_pi_norm u i).trans (le_max_left _ _)
  · simpa only [fuseWindowClass,dite_eq_right hi] using
      ((norm_le_pi_norm (v ⟨P.outputClass i,hi⟩) i).trans (norm_le_pi_norm v _)).trans (le_max_right _ _)

lemma norm_fuseWindowClass_sub (c : C) (u u' : Row k) (v : {b // b ≠ c} → Row k) :
    ‖fuseWindowClass P c (u',v)-fuseWindowClass P c (u,v)‖ ≤ ‖u'-u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_
  by_cases hi : P.outputClass i = c
  · simpa only [Pi.sub_apply,fuseWindowClass,dite_eq_left hi] using norm_le_pi_norm (u'-u) i
  · simp only [Pi.sub_apply,fuseWindowClass,dite_eq_right hi,sub_self,norm_zero]
    exact norm_nonneg _

lemma fuseWindowClass_mask (c : C) (u : Row k) (v : {b // b ≠ c} → Row k) :
    P.mask c (fuseWindowClass P c (u,v)) = P.mask c u := by
  funext i
  by_cases hi : P.outputClass i = c <;> simp [fuseWindowClass,Program.mask,hi]

lemma norm_window_mask_le (c : C) (u : Row k) : ‖P.mask c u‖ ≤ ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun i => ?_
  by_cases hi : P.outputClass i = c
  · simpa only [Program.mask,hi,ite_true] using norm_le_pi_norm u i
  · simpa only [Program.mask,hi,ite_false,norm_zero] using norm_nonneg u

/-- Separating the full population by output class and rejoining the blocks
    exactly preserves its law, even if any of the class marginals are singular. -/
lemma fuseWindowClass_preserving (h : P.jointBorel K) (hk : k ≤ K) (c : C) :
    let ν := Measure.pi (fun j : {b // b ≠ c} => P.classLaw p k j.val)
    MeasurePreserving (fuseWindowClass P c) ((P.classLaw p k c).prod ν) (P.pop p k).law := by
  intro ν
  let μ := (P.pop p k).law
  letI : IsProbabilityMeasure μ := population_probability h hk
  letI (b : C) : IsProbabilityMeasure (P.classLaw p k b) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_mask b).aemeasurable).2 inferInstance
  let Q (u : Row k) (b : C) := P.mask b u
  have hmQ : Measurable Q := measurable_pi_iff.2 fun b => measurable_mask b
  have hQ : MeasurePreserving Q μ (Measure.pi (P.classLaw p k)) :=
    ⟨hmQ,class_pop_mask_factor h hk⟩
  let E := separateClass (Y := fun _ : C => Row k) c
  have hE := (separateClass_preserving (P.classLaw p k) c).comp hQ
  refine ⟨measurable_fuseWindowClass c,?_⟩
  have hFM : fuseWindowClass P c ∘ (E ∘ Q) = id := by
    funext u i
    change (if hc : P.outputClass i = c then (E (Q u)).1 i else (E (Q u)).2 ⟨P.outputClass i,hc⟩ i) = u i
    rw [show (E (Q u)).1 = P.mask c u from separateClass_fst c (Q u)]
    by_cases hi : P.outputClass i = c
    · simp only [dite_eq_left hi,Program.mask,hi,ite_true]
    · rw [dite_eq_right hi]
      rw [show (E (Q u)).2 ⟨P.outputClass i,hi⟩ = P.mask (P.outputClass i) u from separateClass_snd c (Q u) _]
      simp [Program.mask]
  change ((P.classLaw p k c).prod ν).map (fuseWindowClass P c) = μ
  rw [← hE.map_eq,Measure.map_map (measurable_fuseWindowClass c) hE.measurable,hFM,Measure.map_id]

/-- H-cont comparison on the full population gives the same quadratic
    displacement budget on the active class, without trying to observe unused
    padded blocks empirically. -/
lemma rankfree_class_localization (h : P.jointBorel K) (hk : k ≤ K)
    (hM : PolyMoments (P.pop p k).law) (c : C) {d : ℕ} {f : Row k × Row L → ℝ}
    (hf : HCont d (P.pop p k).law (P.pop p k).θ (P.classTest c f)) :
    WindowHCont d (P.classLaw p k c) (P.pop p k).θ (P.classTest c f) := by
  let μ := P.classLaw p k c
  let ν := Measure.pi (fun j : {b // b ≠ c} => P.classLaw p k j.val)
  let θ := (P.pop p k).θ
  let e := fuseWindowClass (k := k) P c
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability h hk
  letI (b : C) : IsProbabilityMeasure (P.classLaw p k b) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_mask b).aemeasurable).2 inferInstance
  letI : IsProbabilityMeasure μ := inferInstanceAs (IsProbabilityMeasure (P.classLaw p k c))
  letI : IsProbabilityMeasure ν := inferInstanceAs (IsProbabilityMeasure (Measure.pi
    (fun j : {b // b ≠ c} => P.classLaw p k j.val)))
  have he : MeasurePreserving e (μ.prod ν) (P.pop p k).law := fuseWindowClass_preserving h hk c
  let Q (u : Row k) (b : C) := P.mask b u
  have hQ : MeasurePreserving Q (P.pop p k).law (Measure.pi (P.classLaw p k)) :=
    ⟨measurable_pi_iff.2 fun b => measurable_mask b,class_pop_mask_factor h hk⟩
  have hE := (separateClass_preserving (P.classLaw p k) c).comp hQ
  have hP := (measurePreserving_fst (μ := μ) (ν := ν)).comp hE
  have hR := (measurePreserving_snd (μ := μ) (ν := ν)).comp hE
  have hμ : PolyMoments μ := by
    intro d
    apply (hP.integrable_comp (by fun_prop)).1
    refine (hM d).mono' (((measurable_const.add hP.measurable.norm).pow_const d).aestronglyMeasurable)
      (ae_of_all _ fun u => ?_)
    change ‖(1+‖(separateClass c (Q u)).1‖)^d‖ ≤ (1+‖u‖)^d
    rw [separateClass_fst,Real.norm_of_nonneg (by positivity)]
    exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (norm_window_mask_le (P := P) c u)) _
  have hν (d : ℕ) : Integrable (fun v => (1+‖v‖)^d) ν := by
    apply (hR.integrable_comp (by fun_prop)).1
    refine (hM d).mono' (((measurable_const.add hR.measurable.norm).pow_const d).aestronglyMeasurable)
      (ae_of_all _ fun u => ?_)
    change ‖(1+‖(separateClass c (Q u)).2‖)^d‖ ≤ (1+‖u‖)^d
    have hh : ‖(separateClass c (Q u)).2‖ ≤ ‖u‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun b => by
        rw [separateClass_snd]
        exact norm_window_mask_le b.val u
    rw [Real.norm_of_nonneg (by positivity)]
    exact pow_le_pow_left₀ (by positivity) (by linarith) _
  obtain ⟨hm,r,hr,A,D,hD,_,hG,N,hNm,hN,hO⟩ := hf
  obtain ⟨hD',hDI⟩ := section_envelope e he (norm_fuseWindowClass c) hμ hν hD
  obtain ⟨N',hN'm,hN'₀,hNs⟩ := section_null e he hNm hN
  refine ⟨hm,r,hr,A,fun δ u => ∫ v, D δ (e (u,v)) ∂ν,hD',hG,N',hN'm,hN'₀,?_⟩
  intro δ hδ hδr u hu w t hw ht
  let L₀ := |P.classTest c f (w,t)-P.classTest c f (u,θ)|
  have hI : (∫ _ : _, L₀ ∂ν) = L₀ := by simp
  change L₀ ≤ _
  rw [← hI]
  refine integral_mono_ae (integrable_const L₀) (hDI δ hδ hδr u) ?_
  filter_upwards [hNs u hu] with v hv
  have he₀ := hO δ hδ hδr (e (u,v)) hv (e (w,v)) t
    ((norm_fuseWindowClass_sub (P := P) c u w v).trans hw) ht
  simp only [e,Program.classTest,fuseWindowClass_mask] at he₀
  exact he₀

lemma classLaw_polyMoments (hM : PolyMoments (P.pop p k).law) (c : C) :
    PolyMoments (P.classLaw p k c) := by
  intro d
  have hm : Measurable (fun u : Row k => (1+‖u‖)^d) := by fun_prop
  apply (integrable_map_measure hm.aestronglyMeasurable (measurable_mask c).aemeasurable).2
  refine (hM d).mono' (hm.comp (measurable_mask c)).aestronglyMeasurable (ae_of_all _ fun u => ?_)
  change ‖(1+‖P.mask c u‖)^d‖ ≤ _
  rw [Real.norm_of_nonneg (by positivity)]
  exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (norm_window_mask_le (P := P) c u)) _

/-- Apply the common rank-free increment calculus to the actual and frozen
    active windows. Both comparison types share the same null hits and budgets. -/
lemma rankfree_increment_window {F : Filter (PosProfile C)} (c : C)
    (G Y : ∀ n : PosProfile C, Draw M n → Fin (Width n) → Row k)
    (t : ∀ n : PosProfile C, Draw M n → Row L)
    {Δ : Row k → Row k → Row L → ℝ}
    (hΔ : QuadraticIncrement (P.classLaw p k c) (P.pop p k).θ Δ)
    (hnull : ∀ N : Set (Row k), MeasurableSet N → (P.classLaw p k c) N = 0 →
      Rate F (fun n => matsLaw M (Width n) {W | ∃ i : Fin (Width n), i.val < n.1 c ∧ P.mask c (G n W i) ∈ N}))
    (hmom : ∀ g : Row k → ℝ, Measurable g → PolyBounded g → ∀ ε > (0 : ℝ),
      Rate F (fun n => matsLaw M (Width n) {W | ε ≤
        |winAvg (n.1 c) (fun i => g (P.mask c (G n W i))) - ∫ u, g u ∂P.classLaw p k c|}))
    (hθ : ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤ ‖t n W-(P.pop p k).θ‖}))
    (hG : ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤ winAvg (n.1 c) (fun i =>
        ‖P.mask c (Y n W i)-P.mask c (G n W i)‖^2)})) :
    ∀ ε > (0 : ℝ), Rate F (fun n => matsLaw M (Width n) {W | ε ≤
      winAvg (n.1 c) (fun i => Δ (P.mask c (Y n W i)) (P.mask c (G n W i)) (t n W))}) := by
  let D := WindowFamily.fixed (L := L) F
  let a (n : PosProfile C) := n.1 c
  let J (n : PosProfile C) : n.1 c ≤ Width n := le_outerWidth n.1 c
  let S : Sample D.Index k L :=
    ⟨fun n => Draw M n,fun _ => inferInstance,fun n => matsLaw M (Width n),a,
      fun n i W => P.mask c (G n W (Fin.castLE (J n) i)),t⟩
  let V (n : D.Index) (i : Fin (S.size n)) (W : S.Ω n) :=
    P.mask c (Y n W (Fin.castLE (J n) i))
  have hCrop (n : PosProfile C) (g : Fin (Width n) → ℝ) :
      avg (fun i : Fin (a n) => g (Fin.castLE (J n) i)) = winAvg (n.1 c) g := by
    unfold avg
    rw [winAvg_self, winAvg_eq (J n)]
  intro ε hε
  have hR := rankfree_increment_transfer (D₀ := D) (S := S) (R := fun _ => Set.univ)
    (fixed_window_rate_algebra (F := F)) (ν := P.classLaw p k c) (θ := (P.pop p k).θ)
    (fun f hm hp δ hδ => by
      have ht := hmom f hm hp δ hδ
      simp only [S,Set.univ_inter]
      simp only [← hCrop] at ht
      exact ht)
    (fun N hN hn => by
      apply (fixed_window_rate_algebra (F := F) (L := L)).mono _ (hnull N hN hn)
      intro n
      apply measure_mono
      rintro W ⟨_,hw⟩
      obtain ⟨i,hi⟩ := Set.mem_iUnion.1 hw
      exact ⟨Fin.castLE (J n) i,i.isLt,hi⟩)
    (fun δ hδ => by
      apply (fixed_window_rate_algebra (F := F) (L := L)).mono _ (hθ δ hδ)
      intro n
      apply measure_mono
      rintro W ⟨_,hw⟩
      exact le_of_lt (show δ < ‖t n W-(P.pop p k).θ‖ from hw))
    V (fun δ hδ => by
      have ht := hG δ hδ
      simp only [S,V,Set.univ_inter]
      simp only [← hCrop] at ht
      exact ht) hΔ hε
  change Rate F _ at hR
  simp only [S,V,Set.univ_inter] at hR
  simp only [← hCrop]
  exact hR

end TensorEngine.BorelFeedback.VarDim
