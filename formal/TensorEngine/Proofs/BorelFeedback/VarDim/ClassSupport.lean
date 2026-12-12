import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.BalancedLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K : ℕ}
variable (P : Program C M L) (v : Convention) (c : C)

variable {P v c} {p : Scales} {F : Filter (PosProfile C)} {k : ℕ}

/-- A bounded parameter-free test is admitted on any class of a constant branch. -/
lemma constant_bounded_exact (h : ConstantHyp P p K) (c : C)
    (y : Row K → ℝ) (hm : Measurable y) (hb : ∃ B : ℝ, ∀ u, |y u| ≤ B) :
    ExactHyp P p K c (y ∘ Prod.fst) := by
  have hm' : Measurable (y ∘ P.mask c) := hm.comp (measurable_mask (P := P) c)
  have hb' : PolyBounded (y ∘ P.mask c) := by
    obtain ⟨D,hD⟩ := hb
    refine ⟨D,0,fun u => ?_⟩
    rw [pow_zero,mul_one]
    exact hD _
  exact constant_to_exact h (h1_parameterFree hm' hb' _ _)

/-- Embed one class's positive coordinates and remove the unused classes. -/
def classFrozenFromPos (c : C) (u : Row (Fintype.card ↑(classPos P p k c))) : Row k :=
  P.mask c (P.frozenEmbed p k fun j =>
    picked (classPos P p k c) u ((Fintype.equivFin ↑(P.pos p k)).symm j).val)

lemma measurable_classFrozenFromPos (c : C) :
    Measurable (classFrozenFromPos (P := P) (p := p) (k := k) c) := by
  apply (measurable_mask (P := P) c).comp (measurable_frozenEmbed.comp ?_)
  exact measurable_pi_iff.2 fun j => by
    unfold picked
    split_ifs
    · exact measurable_pi_apply _
    · exact measurable_const
    · exact measurable_const

lemma classFrozenFromPos_comp_pick (c : C) (u : Row k) :
    classFrozenFromPos (P := P) (p := p) c (pick (classPos P p k c) u) =
      P.mask c (P.frozenEmbed p k (pick (P.pos p k) u)) := by
  unfold classFrozenFromPos Program.frozenEmbed
  apply embed_same_class
  · intro j hj
    have hmem : j.val ∈ classPos P p k c := Finset.mem_filter.2 ⟨j.property,hj⟩
    simp only [Equiv.symm_apply_apply, pick]
    change picked (classPos P p k c) (pick (classPos P p k c) u) j.val = u j.val
    simp [picked,pick,j.val.isLt,hmem]
  · exact fun _ _ => rfl

lemma classFrozenFromPos_map (h : ConstantHyp P p K) (hk : k ≤ K) (c : C) :
    (classPosLaw P p k c).map (classFrozenFromPos (P := P) (p := p) c) = P.classLaw p k c := by
  have hp : Measurable (pick (classPos P p k c)) := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  unfold classPosLaw Program.classLaw
  rw [Measure.map_map (measurable_classFrozenFromPos c) hp]
  apply Measure.map_congr
  filter_upwards [scaled_population_frozen_ae (constant_jointBorel h)
    (fun j hj => constant_frozen_growth h hj) hk] with u hu
  exact (classFrozenFromPos_comp_pick c u).trans (congrArg (P.mask c) hu)

/-- On the exact constant branch every Borel null set is avoided with the same fast-rate constant. -/
lemma constant_local_zero (h : ConstantHyp P p K) (hl : ActiveLimits P v p F K) (hk : k ≤ K) (c : C) :
    ZeroStable P v c k F (P.classLaw p k c) := by
  let b : Coefficients L := fun j _ => P.coef p j
  let q := StagePolicy.hybrid (∅ : Set ℕ) b
  have hf : H1 (P.pop p K).law (P.pop p K).θ (P.classTest c (fun _ : Row K × Row L => 0)) := by
    exact h1_parameterFree measurable_const (PolyBounded.const 0) _ _
  obtain ⟨he,hi,_⟩ := constant_exact_at_frozen h hf
  have hV : Valid P p q K := by
    refine ⟨he,fun i hi' => compHyp_to_osc (hi.1 i hi'),?_⟩
    intro j
    have h' := hi.2 j
    cases hj : P.scalar j with
    | map Φ => trivial
    | moment ψ =>
      rw [hj] at h'
      exact compHyp_to_osc h'
  obtain ⟨S,hS⟩ := (active_prefix_induction hV hl k hk).1
  have hB := constant_jointBorel h
  intro s
  obtain ⟨A,hA,hrare⟩ := S.rare s
  refine ⟨A,hA,hrare.mono fun n hn N hN hnull => ?_⟩
  let I := {i : Fin (Width n) // i.val < n.1 c}
  let B : Set (Fin (Width n) → Row k) := ⋃ i : I, {G | P.mask c (G i.val) ∈ N}
  have hBm : MeasurableSet B :=
    MeasurableSet.iUnion fun j => hN.preimage ((measurable_mask (P := P) c).comp (measurable_pi_apply j.val))
  have hlaw := padded_resampled_law (v := v) hV hk n
  have hmG := measurable_window_run (v := v) hB hk n
  have hmE := measurable_window_resampled (v := v) hB hk n
  have heBad : {W | ∃ i : Fin (Width n), i.val < n.1 c ∧
        (Program.observe P v c (k := k) n W i).1 ∈ N} =
      (P.run v n k) ⁻¹' B := by
    ext W
    constructor
    · rintro ⟨i,hi,hNi⟩
      exact Set.mem_iUnion.2 ⟨⟨i,hi⟩,hNi⟩
    · intro h'
      obtain ⟨i,hi⟩ := Set.mem_iUnion.1 h'
      exact ⟨i.val,i.property,hi⟩
  rw [heBad, ← Measure.map_apply hmG hBm, hlaw, Measure.map_apply hmE hBm]
  let A' := classFrozenFromPos (P := P) (p := p) (k := k) c ⁻¹' N
  have hA'm : MeasurableSet A' := hN.preimage (measurable_classFrozenFromPos c)
  have hA'z : classPosLaw P p k c A' = 0 := by
    unfold A'
    rw [← Measure.map_apply (measurable_classFrozenFromPos c) hN, classFrozenFromPos_map h hk c, hnull]
  let Z : Set (Fin (Width n) → Row k) :=
    ⋃ i : I, S.good n ∩ {E | pick (classPos P p k c) (P.resampled v n E i.val) ∈ A'}
  have hZ : Limits.weightLaw (Width n) k Z = 0 := measure_iUnion_null fun i => S.ac n c A' hA'm hA'z i
  have he (E : Fin (Width n) → Row k) (hE : E ∈ S.good n) (i : I) :
      P.mask c (P.resampled v n E i.val) =
        classFrozenFromPos (P := P) (p := p) c (pick (classPos P p k c) (P.resampled v n E i.val)) := by
    have hG := (hS.1 n E hE).1 i.val
    rw [classFrozenFromPos_comp_pick]
    have he : P.deadAt p (∅ : Set ℕ) k = ∅ := by simp [Program.deadAt]
    have hd : Fintype.card ↑(P.deadAt p (∅ : Set ℕ) k) = 0 := by simp [he]
    letI : Subsingleton (Row (Fintype.card ↑(P.deadAt p (∅ : Set ℕ) k))) := by
      rw [hd]
      infer_instance
    let w := P.resampled v n E i.val
    change w = P.embed p ∅ b k (P.scalars n (P.resampled v n E)) (pick (P.pos p k) w)
      (pick (P.deadAt p ∅ k) w) at hG
    rw [show pick (P.deadAt p ∅ k) w = 0 from Subsingleton.elim _ _] at hG
    exact congrArg (P.mask c) hG
  have hsub : P.resampled v n ⁻¹' B ⊆ (Set.univ \ S.good n) ∪ Z := by
    intro E hE
    by_cases hG : E ∈ S.good n
    · obtain ⟨i,hi⟩ := Set.mem_iUnion.1 hE
      have hn' : P.mask c (P.resampled v n E i.val) ∈ N := hi
      rw [he E hG i] at hn'
      exact Or.inr (Set.mem_iUnion.2 ⟨i,hG,hn'⟩)
    · exact Or.inl ⟨Set.mem_univ _,hG⟩
  exact ((measure_mono hsub).trans (measure_union_le _ _)).trans
    (by rwa [hZ,add_zero])

end TensorEngine.BorelFeedback.VarDim
