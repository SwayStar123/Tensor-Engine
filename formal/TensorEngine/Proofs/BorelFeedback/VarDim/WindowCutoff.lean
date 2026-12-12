import TensorEngine.Proofs.BorelFeedback.VarDim.PrefixTransport
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedData
import TensorEngine.Proofs.BorelFeedback.VarDim.ScalarRates

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

lemma family_resRate_mono {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {A B : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)}
    (h : ∀ z, A z ⊆ B z) (hB : familyResRate D B) : familyResRate D A :=
  hD.mono (fun z => measure_mono (h z)) hB

lemma family_resRate_union {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    {A B : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k)}
    (hA : familyResRate D A) (hB : familyResRate D B) : familyResRate D (fun z => A z ∪ B z) :=
  hD.mono (fun _ => measure_union_le _ _) (hD.add hA hB)

/-- Outer probabilities preserve inclusion, with no measurability requirement. -/
lemma resRate_mono {A B : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)}
    (h : ∀ n, A n ⊆ B n) (hB : resRate F B) : resRate F A := by
  intro s
  obtain ⟨D,hD,ht⟩ := hB s
  exact ⟨D,hD,ht.mono fun n hn => (measure_mono (h n)).trans hn⟩

/-- A finite union of bad events has the same all-order rate. -/
lemma resRate_union {A B : ∀ n : PosProfile C, Set (Fin (Width n) → Row k)}
    (hA : resRate F A) (hB : resRate F B) : resRate F (fun n => A n ∪ B n) := by
  intro s
  obtain ⟨D,hD,ht⟩ := hA s
  obtain ⟨D',hD',ht'⟩ := hB s
  refine ⟨D+D',ENNReal.add_ne_top.2 ⟨hD,hD'⟩,?_⟩
  filter_upwards [ht,ht'] with n hn hn'
  exact (measure_union_le _ _).trans ((add_le_add hn hn').trans_eq ENNReal.add_div.symm)

lemma resRate_biUnion {ι : Type*} (J : Finset ι)
    (A : ι → ∀ n : PosProfile C, Set (Fin (Width n) → Row k))
    (h : ∀ j ∈ J, resRate F (A j)) : resRate F (fun n => ⋃ j ∈ J, A j n) := by
  classical
  induction J using Finset.induction_on with
  | empty =>
    intro s
    exact ⟨0, by simp, Filter.Eventually.of_forall fun n => by simp⟩
  | @insert a J ha ih =>
    simpa only [Finset.set_biUnion_insert] using resRate_union (h a (Finset.mem_insert_self a J))
      (ih fun j hj => h j (Finset.mem_insert_of_mem hj))

/-- Profiles whose minimum width lies below a fixed cutoff cost only a finite rate constant. -/
lemma resRate_small_min (m : ℕ) :
    resRate F (fun n => {E : Fin (Width n) → Row k | minDim n.1 < m}) := by
  intro s
  refine ⟨(m : ℝ≥0∞)^s, ENNReal.pow_ne_top (by simp), Filter.Eventually.of_forall fun n => ?_⟩
  by_cases hn : minDim n.1 < m
  · calc
      _ ≤ 1 := prob_le_one
      _ ≤ (m : ℝ≥0∞)^s / (minDim n.1 : ℝ≥0∞)^s := by
        have h₀ : (minDim n.1 : ℝ≥0∞)^s ≠ 0 :=
          pow_ne_zero _ (Nat.cast_ne_zero.2 (minDim_pos n.2).ne')
        have htop : (minDim n.1 : ℝ≥0∞)^s ≠ ⊤ := ENNReal.pow_ne_top (by simp)
        apply (ENNReal.le_div_iff_mul_le (Or.inl h₀) (Or.inl htop)).2
        simpa only [one_mul] using pow_le_pow_left' (by exact_mod_cast hn.le) s
  · simp [hn]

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
    Measurable (P.resampled v n (k := k)) := by
  unfold Program.resampled
  rw [← clip_resampling P.mat P.tr (P.paddedWith v n (fun _ => none)) K (Width n) k hk]
  exact GenX.measurable_resGen P.mat P.tr _ (measurable_clip_padded (v := v) hB n) k

lemma measurableSet_window_restrict (hB : P.jointBorel K) (hk : k ≤ K) (n : PosProfile C) :
    MeasurableSet (restrict P v p q n k) := by
  cases q with
  | hybrid _ _ => exact MeasurableSet.univ
  | restricted =>
    exact (measurable_window_resampled hB hk n) (measurableSet_window_rankRows hB hk n)

/-- Intersect finitely many active Gram, cross and moment tolerances before the rank update. -/
lemma exists_family_seed_cutoff {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (h : P.jointBorel K) (hk : k ≤ K) (hs : FamilySeedRates P v p D q k)
    {ι : Type*} (J : Finset ι) (S : ι → C × (Row k × Row L → ℝ))
    (hS : ∀ j ∈ J, Measurable (S j).2 ∧ S j ∈ SeedTests P p k) (δ : ℝ) (hδ : 0 < δ) :
    ∃ T : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (T z) ∧ T z ⊆ familyRestrict (P := P) (p := p) (v := v) D q z k) ∧
      familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k \ T z) ∧
      ∀ z E, E ∈ T z → ∀ j ∈ J, |winAvg ((D.profile z).1 (S j).1)
        (fun i => (S j).2 (familyResampled (P := P) (v := v) D z E i, P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E))) -
          ∫ u, (S j).2 (u, (P.pop p k).θ) ∂(P.pop p k).law| < δ := by
  let R := familyRestrict (P := P) (p := p) (v := v) D q
  let e (z : D.Index) (j : ι) (E : Fin (Width (D.profile z)) → Row k) :=
    |winAvg ((D.profile z).1 (S j).1) (fun i => (S j).2 (familyResampled (P := P) (v := v) D z E i, P.scalarsWith (D.profile z) (D.seed z) (familyResampled (P := P) (v := v) D z E))) -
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
      (((measurable_pi_apply i).comp hme).prodMk ((measurable_window_scalars_with hB (D.profile z) (D.seed z) (Width (D.profile z)) k).comp hme))
  refine ⟨T, fun z => ⟨(hR z).diff (MeasurableSet.biUnion (Finset.countable_toSet J) (hbad z)),
    Set.diff_subset⟩, ?_, ?_⟩
  · apply family_resRate_mono hD _
      (family_rate_biUnion hD (fun z => Limits.weightLaw (Width (D.profile z)) k) J bad
        (fun j hj => hs (S j) (hS j hj).2 δ hδ))
    intro z E hE
    exact not_not.1 (fun hn => hE.2 ⟨hE.1,hn⟩)
  · intro z E hE j hj
    exact lt_of_not_ge fun hn => hE.2 (Set.mem_iUnion₂.2 ⟨j,hj,hE.1,hn⟩)

/-- Intersect finitely many active Gram, cross and moment tolerances before the rank update. -/
lemma exists_window_seed_cutoff (h : Valid P p q K) (hk : k ≤ K) (hs : SeedRates P v p F q k)
    {ι : Type*} (J : Finset ι) (S : ι → C × (Row k × Row L → ℝ))
    (hS : ∀ j ∈ J, Measurable (S j).2 ∧ S j ∈ SeedTests P p k) (δ : ℝ) (hδ : 0 < δ) :
    ∃ T : ∀ n : PosProfile C, Set (Fin (Width n) → Row k),
      (∀ n, MeasurableSet (T n) ∧ T n ⊆ restrict P v p q n k) ∧
      resRate F (fun n => restrict P v p q n k \ T n) ∧
      ∀ n E, E ∈ T n → ∀ j ∈ J, |winAvg (n.1 (S j).1)
        (fun i => (S j).2 (P.resampled v n E i, P.scalars n (P.resampled v n E))) -
          ∫ u, (S j).2 (u, (P.pop p k).θ) ∂(P.pop p k).law| < δ :=
  exists_family_seed_cutoff fixed_window_rate_algebra (valid_jointBorel h) hk hs J S hS δ hδ

end TensorEngine.BorelFeedback.VarDim
