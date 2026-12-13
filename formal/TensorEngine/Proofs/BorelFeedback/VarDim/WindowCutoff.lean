import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCore
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedData

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

/-- Profiles whose minimum width lies below a fixed cutoff cost only a finite rate constant. -/
lemma resRate_small_min (m : ℕ) :
    resRate F (fun n => {E : Fin (Width n) → Row k | minDim n.1 < m}) := by
  exact Rate.FilterRate.of_ge (fun n => minDim_pos n.2) m (fun _ => prob_le_one) fun n hn => by
    simp [not_lt.mpr hn]

lemma measurable_family_resampled (D : WindowFamily C L) (hB : P.jointBorel K) (hk : k ≤ K)
    (z : D.Index) : Measurable (familyResampled (P := P) (v := v) D z (k := k)) := by
  let n := D.profile z
  unfold familyResampled
  rw [← clip_resampling P.mat P.tr (P.paddedWith v n (D.seed z)) K (Width n) k hk]
  exact GenX.measurable_resGen P.mat P.tr _ (measurable_clip_padded_with (v := v) hB n (D.seed z)) k

lemma measurableSet_family_restrict (D : WindowFamily C L) (hB : P.jointBorel K) (hk : k ≤ K)
    (z : D.Index) : MeasurableSet (familyRestrict (P := P) (v := v) (p := p) D q z k) := by
  cases q with
  | hybrid _ _ => exact MeasurableSet.univ
  | restricted =>
    exact (measurable_family_resampled D hB hk z) (measurableSet_family_rankRows D hB hk z)

/-- The width-dependent innovation sampler is Borel on the finite program horizon. -/
lemma measurable_window_resampled (hB : P.jointBorel K) (hk : k ≤ K) (n : PosProfile C) :
    Measurable (P.resampled v n (k := k)) :=
  measurable_family_resampled (WindowFamily.fixed (L := L) (⊤ : Filter (PosProfile C))) hB hk n

/-- Intersect finitely many active Gram, cross and moment tolerances before the rank update. -/
lemma exists_family_seed_cutoff {D : WindowFamily C L} (hD : Rate.RateClosed D.rate)
    (h : P.jointBorel K) (hk : k ≤ K) (hs : FamilySeedRates P v p D q k)
    {ι : Type*} (J : Finset ι) (S : ι → C × (Row k × Row L → ℝ))
    (hS : ∀ j ∈ J, Measurable (S j).2 ∧ S j ∈ SeedTests P p k) (δ : ℝ) (hδ : 0 < δ) :
    ∃ T : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (T z) ∧ T z ⊆ familyRestrict (P := P) (p := p) (v := v) D q z k) ∧
      familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k \ T z) ∧
      ∀ z E, E ∈ T z → ∀ j ∈ J, |winAvg ((D.profile z).1 (S j).1)
        (fun i => (S j).2 (familyResampled (P := P) (v := v) D z E i,
            P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E))) -
          ∫ u, (S j).2 (u, (P.pop p k).θ) ∂(P.pop p k).law| < δ := by
  let R := familyRestrict (P := P) (p := p) (v := v) D q
  let e (z : D.Index) (j : ι) (E : Fin (Width (D.profile z)) → Row k) :=
    |winAvg ((D.profile z).1 (S j).1) (fun i => (S j).2 (familyResampled (P := P)
        (v := v) D z E i, P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E))) -
      ∫ u, (S j).2 (u, (P.pop p k).θ) ∂(P.pop p k).law|
  let bad (j : ι) (z : D.Index) := R z k ∩ {E | δ ≤ e z j E}
  let T (z : D.Index) := R z k \ (⋃ j ∈ J, bad j z)
  have hB := h
  have hR (z : D.Index) : MeasurableSet (R z k) := measurableSet_family_restrict D hB hk z
  have hbad (z : D.Index) (j : ι) (hj : j ∈ J) : MeasurableSet (bad j z) := by
    have hme := measurable_family_resampled (v := v) D hB hk z
    apply (hR z).inter (measurableSet_le measurable_const ?_)
    apply Measurable.abs
    refine Measurable.sub_const ?_ _
    exact measurable_winAvg _ fun i => (hS j hj).1.comp
      (((measurable_pi_apply i).comp hme).prodMk ((measurable_window_scalars_with hB
          (D.profile z) (D.seed z) (Width (D.profile z)) k).comp hme))
  refine ⟨T, fun z => ⟨(hR z).diff (MeasurableSet.biUnion (Finset.countable_toSet J) (hbad z)),
    Set.diff_subset⟩, ?_, ?_⟩
  · apply hD.subset _
      (hD.biUnion (μ := (fun z => Limits.weightLaw (Width (D.profile z)) k)) J (A := bad)
        (fun j hj => hs (S j) (hS j hj).2 δ hδ))
    intro z E hE
    exact not_not.1 (fun hn => hE.2 ⟨hE.1,hn⟩)
  · intro z E hE j hj
    exact lt_of_not_ge fun hn => hE.2 (Set.mem_iUnion₂.2 ⟨j,hj,hE.1,hn⟩)

end TensorEngine.BorelFeedback.VarDim
