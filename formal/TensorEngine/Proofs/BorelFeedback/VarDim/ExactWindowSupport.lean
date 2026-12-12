import TensorEngine.Proofs.BorelFeedback.VarDim.WindowFacts
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {D : WindowFamily C L}
  {q : StagePolicy L} {dead : Set ℕ} {b : Coefficients L}

private lemma gate_at_mask_congr {a : ℕ} (ha : a ≤ k) {c : C}
    (hc : P.inputClass a = c) (u u' : Row k) (t : Row L)
    (he : P.mask c u = P.mask c u') :
    P.gate a (GenX.restrRow ha u) t = P.gate a (GenX.restrRow ha u') t := by
  unfold Program.gate
  have hp : P.mask (P.inputClass a) (GenX.restrRow ha u) =
      P.mask (P.inputClass a) (GenX.restrRow ha u') := by
    change GenX.restrRow ha (P.mask (P.inputClass a) u) =
      GenX.restrRow ha (P.mask (P.inputClass a) u')
    rw [hc,he]
  rw [hp]

/-- The zero-gate identity has one exception in its own input class. The test
    of membership in this exception is independent of all other row windows. -/
lemma exact_window_localize (h : WindowFacts P p q K) (hk : k ≤ K)
    (hx : P.exact p dead b k) :
    let c := P.inputClass k
    ∃ r > (0 : ℝ), ∃ N : Set (Row (Fintype.card ↑(classPos P p k c))),
      MeasurableSet N ∧ classPosLaw P p k c N = 0 ∧
      ∀ u, classPack P (P.pos p k) u c ∉ N → ∀ z t, ‖t-(P.pop p k).θ‖ ≤ r →
        let w := P.embed p dead b k t u z
        P.gate k w t = ∑ a ∈ P.keep p k (cls P.mat P.tr k),
          b k t a * (if ha : a ≤ k then P.gate a (GenX.restrRow ha w) t else 0) := by
  intro c
  obtain ⟨r,hr,N,hNm,hN₀,hSc,hx⟩ := hx
  let J := P.pos p k
  let e := classSlice P J c
  let μ := classPosLaw P p k c
  let ν := Measure.pi (fun j : {a // a ≠ c} => classPosLaw P p k j.val)
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability (h.borel) hk
  letI (a : C) : IsProbabilityMeasure (classPosLaw P p k a) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  letI : IsProbabilityMeasure μ := inferInstanceAs (IsProbabilityMeasure (classPosLaw P p k c))
  letI : IsProbabilityMeasure ν := inferInstanceAs (IsProbabilityMeasure (Measure.pi
    (fun j : {a // a ≠ c} => classPosLaw P p k j.val)))
  have hMP : MeasurePreserving e (P.reducedLaw p k) (μ.prod ν) := classSlice_preserving h.borel hk c
  obtain ⟨N',hN'm,hN'₀,hNs⟩ := class_section_null (μ := μ) (ν := ν) e hMP hNm hN₀
  refine ⟨r,hr,N',hN'm,hN'₀,?_⟩
  intro u hu z t ht
  obtain ⟨y,hy⟩ := (hNs (classPack P J u c) hu).exists
  let u' := e.symm (classPack P J u c,y)
  have h' : classPack P J u' c = classPack P J u c := by
    rw [← classSlice_fst]
    exact congrArg Prod.fst (e.apply_symm_apply _)
  let w := P.embed p dead b k t u z
  let w' := P.embed p dead b k t u' z
  have hw : P.mask c w = P.mask c w' := by
    apply embed_same_class
    · intro a ha
      let a' : ↑(classPos P p k c) := ⟨a.val,Finset.mem_filter.2 ⟨a.property,ha⟩⟩
      exact (classPack_at J u c a').symm.trans
        ((congrFun h'.symm (Fintype.equivFin _ a')).trans (classPack_at J u' c a'))
    · exact fun _ _ => rfl
  dsimp only
  calc
    P.gate k w t = P.gate k w' t := gate_at_mask_congr le_rfl rfl w w' t hw
    _ = _ := (hx u' hy z t ht).trans (Finset.sum_congr rfl fun a ha => by
      have hlt := (mem_retained_iff.1 ha).1
      obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 (mem_retained_iff.1 ha).2.1
      have hc : P.inputClass a = c := by simp [c,Program.inputClass,hm,ht]
      simp only [dite_eq_left hlt.le]
      rw [gate_at_mask_congr hlt.le hc w w' t hw])

/-- Before a live exact update, its full padded input lies in the empirical
    retained span on a Borel event whose excluded probability has every rate. -/
lemma family_exact_input_cutoff (hD : WindowRateAlgebra D)
    (h : WindowFacts P p (.hybrid dead b) K) (hk : k < K) (hz : P.pivot p k = 0) (hd : k ∉ dead)
    (S : WindowSupportFor (D := D) P v p (.hybrid dead b) k)
    (hr : HybridReconstructionFor (D := D) P v p S)
    (ht : FamilyScalarRates (D := D) P v p (.hybrid dead b) k) :
    ∃ T : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (T z) ∧ T z ⊆ S.good z) ∧
      familyResRate D (fun z => S.good z \ T z) ∧
      ∀ z E, E ∈ T z →
        let G := familyResampled (P := P) (v := v) D z E
        let t := P.scalarsWith (D.profile z) (D.seed z) G
        let x := GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) G
        x k = ∑ a ∈ P.keep p k (cls P.mat P.tr k), b k t a • x a := by
  let c := P.inputClass k
  let J := P.keep p k (cls P.mat P.tr k)
  obtain ⟨r,hr₀,N,hNm,hN₀,hx⟩ := exact_window_localize h hk.le (h.core.exact k hk hz hd)
  let G (z : D.Index) := familyResampled (P := P) (v := v) D z (k := k)
  let t (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    P.scalarsWith (D.profile z) (D.seed z) (G z E)
  let I (z : D.Index) := {i : Fin (Width (D.profile z)) // i.val < (D.profile z).1 c}
  let B (z : D.Index) := ⋃ i : I z, {E | pick (classPos P p k c) (G z E i.val) ∈ N}
  let T (z : D.Index) := (S.good z \ B z) ∩ {E | ‖t z E-(P.pop p k).θ‖ ≤ r}
  have hB := h.borel
  have hmG (z : D.Index) : Measurable (G z) := measurable_family_resampled D hB hk.le z
  have hmT (z : D.Index) : Measurable (t z) :=
    (measurable_window_scalars_with hB (D.profile z) (D.seed z) _ _).comp (hmG z)
  have hmB (z : D.Index) : MeasurableSet (B z) :=
    MeasurableSet.iUnion fun i => hNm.preimage
      ((measurable_pick _).comp ((measurable_pi_apply i.val).comp (hmG z)))
  have hBZ (z : D.Index) : Limits.weightLaw (Width (D.profile z)) k (S.good z ∩ B z) = 0 := by
    rw [show S.good z ∩ B z = ⋃ i : I z, S.good z ∩
        {E | pick (classPos P p k c) (G z E i.val) ∈ N} from Set.inter_iUnion _ _]
    exact measure_iUnion_null fun i => S.ac z c N hNm hN₀ i
  refine ⟨T,fun z => ⟨((S.measurable z).diff (hmB z)).inter
    (measurableSet_le ((hmT z).sub measurable_const).norm measurable_const),
    fun _ hE => hE.1.1⟩,?_,?_⟩
  · apply hD.mono _ (ht r hr₀)
    intro z
    suffices hsub : S.good z \ T z ⊆ (S.good z ∩ B z) ∪
        (familyRestrict (P := P) (v := v) (p := p) D (.hybrid dead b) z k ∩
          {E | r ≤ ‖t z E-(P.pop p k).θ‖}) by
      exact (measure_mono hsub).trans (by
        simpa only [hBZ z,zero_add] using measure_union_le (μ := Limits.weightLaw (Width (D.profile z)) k)
          (S.good z ∩ B z) (_ ∩ {E | r ≤ ‖t z E-(P.pop p k).θ‖}))
    intro E hE
    by_cases hBad : E ∈ B z
    · exact Or.inl ⟨hE.1,hBad⟩
    · have hlt : r < ‖t z E-(P.pop p k).θ‖ := lt_of_not_ge fun hh => hE.2 ⟨⟨hE.1,hBad⟩,hh⟩
      exact Or.inr ⟨S.subset z hE.1,hlt.le⟩
  · intro z E hE
    let n := D.profile z
    let X : GenX.InMap := P.paddedWith v n (D.seed z)
    let x := GenX.xin X (G z E)
    have hAct (a : ℕ) (ha : a ∈ J) : P.inputClass a = c ∧ P.normalizer v a = P.normalizer v k := by
      obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 (mem_retained_iff.1 ha).2.1
      have hi : P.inputClass a = P.inputClass k := by simp [Program.inputClass,hm,ht]
      exact ⟨hi,by cases v <;> simp [Program.normalizer,hm,hi]⟩
    funext i
    rw [Finset.sum_apply]
    have hEach (a : ℕ) (ha : a ∈ J) :
        x a i = if i.val < n.1 c then √((Width n : ℝ)/n.1 (P.normalizer v k)) *
          P.gate a (GenX.restrRow ((mem_retained_iff.1 ha).1.le) (G z E i)) (t z E) else 0 := by
      simpa only [(hAct a ha).1,(hAct a ha).2] using
        window_xin_eq (P := P) (v := v) n (D.seed z) (G z E) ((mem_retained_iff.1 ha).1.le) i
    change x k i = ∑ a ∈ J, (b k (t z E) a • x a) i
    have hxk : x k i = if i.val < n.1 c then √((Width n : ℝ)/n.1 (P.normalizer v k)) *
        P.gate k (G z E i) (t z E) else 0 :=
      window_xin_eq (P := P) (v := v) n (D.seed z) (G z E) le_rfl i
    rw [hxk]
    by_cases hi : i.val < n.1 c
    · let u := pick (P.pos p k) (G z E i)
      let w := pick (P.deadAt p dead k) (G z E i)
      have hN : classPack P (P.pos p k) u c ∉ N := by
        unfold u
        rw [classPack_pick]
        intro hn
        exact hE.1.2 (Set.mem_iUnion.2 ⟨⟨i,hi⟩,hn⟩)
      have hRow : G z E i = P.embed p dead b k (t z E) u w := (hr.1 z E hE.1.1).1 i
      have hGate := hx u hN w (t z E) hE.2
      change P.gate k (P.embed p dead b k (t z E) u w) (t z E) = _ at hGate
      rw [← hRow] at hGate
      rw [if_pos hi,hGate,Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro a ha
      rw [Pi.smul_apply,hEach a ha,if_pos hi,dite_eq_left (mem_retained_iff.1 ha).1.le,smul_eq_mul]
      ring
    · rw [if_neg hi]
      exact (Finset.sum_eq_zero fun a ha => by rw [Pi.smul_apply,hEach a ha,if_neg hi,smul_zero]).symm

end TensorEngine.BorelFeedback.VarDim
