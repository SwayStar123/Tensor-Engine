import TensorEngine.Proofs.BorelFeedback.VarDim.ObservedRows
import TensorEngine.Proofs.BorelFeedback.VarDim.RankZeroLocal
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassWindowEnvelope

open MeasureTheory Filter Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {p : Scales} {v : Convention}
    {F : Filter (PosProfile C)}

/-- A relation tested on one class, with one exceptional set for the whole scalar neighbourhood. -/
def LocalIdentity (P : Program C M L) (p : Scales) (b : Coefficients L) (c : C)
    (A : Set (Row k × Row L)) : Prop :=
  ∃ r > (0 : ℝ), ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw p k N = 0 ∧
    ∀ u ∉ N, ∀ t, ‖t-(P.pop p k).θ‖ ≤ r →
      (P.mask c (P.embed p ∅ b k t u 0),t) ∈ A

/-- Localize the uniform identity to the retained coordinates of its own class. -/
private lemma local_identity_section (h : Valid P p (.hybrid ∅ b) K) (hk : k ≤ K) (c : C)
    {A : Set (Row k × Row L)} (ha : LocalIdentity P p b c A) :
    ∃ r > (0 : ℝ), ∃ N : Set _, MeasurableSet N ∧ classPosLaw P p k c N = 0 ∧
      ∀ u : Row k, pick (classPos P p k c) u ∉ N → ∀ t, ‖t-(P.pop p k).θ‖ ≤ r →
        u = P.embed p ∅ b k t (pick (P.pos p k) u) (pick (P.deadAt p ∅ k) u) →
          (P.mask c u,t) ∈ A := by
  obtain ⟨r,hr,N,hN,hN₀,ho⟩ := ha
  letI : IsProbabilityMeasure (P.pop p k).law := population_probability (valid_jointBorel h) hk
  letI (i : C) : IsProbabilityMeasure (classPosLaw P p k i) :=
    (Measure.isProbabilityMeasure_map_iff (measurable_pick _).aemeasurable).2 inferInstance
  let e := classSlice P (P.pos p k) c
  obtain ⟨S,hS,hS₀,hsec⟩ := class_section_null (μ := classPosLaw P p k c)
    (ν := Measure.pi fun i : {i // i ≠ c} => classPosLaw P p k i.val)
    e (classSlice_preserving (valid_jointBorel h) hk c) hN hN₀
  refine ⟨r,hr,S,hS,hS₀,?_⟩
  intro u hu t ht he
  obtain ⟨x,hx⟩ := (hsec _ hu).exists
  let y := e.symm (pick (classPos P p k c) u,x)
  have hy : classPack P (P.pos p k) y c = classPack P (P.pos p k) (pick (P.pos p k) u) c := by
    rw [← classSlice_fst,classPack_pick]
    exact congrArg Prod.fst (e.apply_symm_apply _)
  have hd : pick (P.deadAt p ∅ k) u = 0 := by
    funext i
    have hi := ((Fintype.equivFin ↑(P.deadAt p ∅ k)).symm i).property
    simp [Program.deadAt] at hi
  rw [hd] at he
  have heq : P.mask c (P.embed p ∅ b k t y 0) = P.mask c u := by
    rw [← classEmbed_pack,hy,classEmbed_pack,← he]
  exact heq ▸ ho y hx t ht

/-- The active support transports a Borel identity simultaneously to every row of its class. -/
lemma exact_relation_rate (h : Valid P p (.hybrid ∅ b) K) (hl : ActiveLimits P v p F K)
    (hk : k ≤ K) (c : C) {A : Set (Row k × Row L)}
    (hm : MeasurableSet A) (ha : LocalIdentity P p b c A) :
    Rate F fun n => matsLaw M (Width n) {W |
      ∃ i : Fin (Width n), i.val < n.1 c ∧ Program.observe P v c n W i ∉ A} := by
  obtain ⟨r,hr,N,hN,hN₀,ho⟩ := local_identity_section h hk c ha
  obtain ⟨⟨S,hS⟩,_,hs⟩ := active_prefix_induction h hl k hk
  let B (n : PosProfile C) := {G : Fin (Width n) → Row k |
    ∃ i : Fin (Width n), i.val < n.1 c ∧ (P.mask c (G i),P.scalars n G) ∉ A}
  apply matrix_rate_of_resampled h hk B
  · intro n
    simp only [B,Set.setOf_exists]
    exact MeasurableSet.iUnion fun i => (MeasurableSet.const _).inter
      (hm.compl.preimage (((measurable_mask c).comp (measurable_pi_apply i)).prodMk
        (measurable_window_scalars (valid_jointBorel h) n _ _)))
  have hd := fixed_window_rate_algebra (F := F) (L := L)
  apply hd.mono _ (hd.add S.rare (hs r hr))
  intro n
  let I := {i : Fin (Width n) // i.val < n.1 c}
  let Z := ⋃ i : I, S.good n ∩ {E | pick (classPos P p k c) (P.resampled v n E i.val) ∈ N}
  have hz : Limits.weightLaw (Width n) k Z = 0 := measure_iUnion_null fun i => S.ac n c N hN hN₀ i
  have hsub : P.resampled v n ⁻¹' B n ⊆ ((Set.univ \ S.good n) ∪
      (Set.univ ∩ {E | r ≤ ‖P.scalars n (P.resampled v n E)-(P.pop p k).θ‖})) ∪ Z := by
    rintro E ⟨i,hi,hbad⟩
    by_contra hn
    have hg : E ∈ S.good n := by
      by_contra h'
      exact hn (Or.inl (Or.inl ⟨Set.mem_univ _,h'⟩))
    have ht : ‖P.scalars n (P.resampled v n E)-(P.pop p k).θ‖ < r :=
      lt_of_not_ge fun h' => hn (Or.inl (Or.inr ⟨Set.mem_univ _,h'⟩))
    exact hbad (ho _ (fun h' => hn (Or.inr (Set.mem_iUnion.2 ⟨⟨i,hi⟩,hg,h'⟩))) _ ht.le
      ((hS.1 n E hg).1 i))
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ?_)
  rw [hz,add_zero]
  exact measure_union_le _ _

end TensorEngine.BorelFeedback.VarDim
