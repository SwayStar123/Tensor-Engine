import TensorEngine.Proofs.BorelFeedback.VarDim.DeadWindowResidual
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactWindowSupport
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowZeroAppend
import TensorEngine.Proofs.BorelFeedback.VarDim.ZeroRegressionCutoff

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {F : Filter (PosProfile C)} {v : Convention} {p : Scales}
    {q : StagePolicy L} {D : WindowFamily C L}

/-- Restrict a support certificate to a second measurable good event with a family-rate complement. -/
def family_support_refine (hD : WindowRateAlgebra D)
    (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k)
    (B : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k))
    (hB : ∀ z, MeasurableSet (B z)) (hRate : familyResRate D (fun z => S.good z \ B z)) :
    WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k := by
  refine ⟨fun z => S.good z ∩ B z,fun z => (S.measurable z).inter (hB z),
    fun z => Set.inter_subset_left.trans (S.subset z),?_,?_⟩
  · apply family_resRate_mono hD _ (family_resRate_union hD S.rare hRate)
    intro z E hE
    by_cases he : E ∈ S.good z
    · exact Or.inr ⟨he,fun hb => hE.2 ⟨he,hb⟩⟩
    · exact Or.inl ⟨hE.1,he⟩
  · intro z c N hN h0 i
    apply measure_mono_null _ (S.ac z c N hN h0 i)
    rintro E ⟨⟨he,_⟩,hE⟩
    exact ⟨he,hE⟩

/-- A zero pivot admits no new retained coordinate in any class. Null avoidance therefore
    carries over by prefix projection, independently of how the singular slot is reconstructed. -/
def family_zero_support (hD : WindowRateAlgebra D) (hB : P.jointBorel K) (hk : k < K)
    (hz : P.pivot p k = 0) (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k) :
    WindowSupportFor (D := D) (P := P) (v := v) (p := p) q (k+1) := by
  let A (z : D.Index) := initCol ⁻¹' S.good z ∩ familyRestrict (P := P) (v := v) (p := p) D q z (k+1)
  refine ⟨A,fun z => ((measurable_initCol (Width (D.profile z)) k) (S.measurable z)).inter
    (measurableSet_family_restrict D hB (Nat.succ_le_iff.2 hk) z),fun _ => Set.inter_subset_right,?_,?_⟩
  · apply family_resRate_mono hD _ (family_resRate_init hD S.rare)
    intro z E hE
    exact ⟨family_restrict_init D z hE.1,fun h => hE.2 ⟨h,hE.1⟩⟩
  · intro z c N hN hN0 i
    let G := familyResampled (P := P) (v := v) D z (k := k)
    have hn : ¬ (0 < P.pivot p k ∧ P.outputClass k = c) := fun h => by simpa [hz] using h.1
    let lift := carryClassPos (P := P) (p := p) c hn
    have hl : Measurable lift := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    let C' := lift ⁻¹' N
    have hCm : MeasurableSet C' := hN.preimage hl
    have hC : classPosLaw P p k c C' = 0 := by
      rw [← Measure.map_apply hl hN,classPosLaw_carry hB hk c hn]
      exact hN0
    let B := S.good z ∩ {E | pick (classPos P p k c) (G E i.val) ∈ C'}
    have hB0 : Limits.weightLaw (Width (D.profile z)) k B = 0 := S.ac z c C' hCm hC i
    have hmap := Measure.le_map_apply (μ := Limits.weightLaw (Width (D.profile z)) (k+1))
      (measurable_initCol (Width (D.profile z)) k).aemeasurable B
    rw [weightLaw_map_initCol,hB0,le_zero_iff] at hmap
    apply measure_mono_null _ hmap
    rintro E ⟨hE,hMem⟩
    refine ⟨hE.1,?_⟩
    change lift (pick (classPos P p k c) (G (initCol E) i.val)) ∈ N
    rw [show G (initCol E) = initCol (familyResampled (P := P) (v := v) D z E) from
      (family_resampled_init D z E).symm]
    let w := familyResampled (P := P) (v := v) D z E i.val
    change carryClassPos (P := P) (p := p) c hn (pick (classPos P p k c) (Fin.init w)) ∈ N
    rw [pick_init_carry c hn]
    exact hMem

/-- A zero step off the designated dead set is exact: the finite input relation
    gives the output relation, without any stability of matrix pseudoinverses. -/
lemma family_live_zero_reconstruction {T : (d : ℕ) → (Row d → ℝ) → Prop} {dead : Set ℕ} {b : Coefficients L}
    (hD : WindowRateAlgebra D) (h : WindowFacts P p (.hybrid dead b) K) (hk : k < K)
    (hz : P.pivot p k = 0) (hd : k ∉ dead)
    (hs : FamilyInvariant (D := D) P v p T (.hybrid dead b) k) :
    ∃ S' : WindowSupportFor (D := D) P v p (.hybrid dead b) (k+1),
      ReconstructionFor (D := D) P v p (.hybrid dead b) S' := by
  obtain ⟨S,hS⟩ := hs.1
  have hB := h.borel
  obtain ⟨T,hT,hTr,hX⟩ := family_exact_input_cutoff hD h hk hz hd S hS hs.2.2
  let S₀ := family_support_refine hD S T (fun z => (hT z).1) hTr
  let S' := family_zero_support hD hB hk hz S₀
  have hDlast : Fin.last k ∉ P.deadAt p dead (k+1) := by simp [Program.deadAt,hd]
  refine ⟨S',?_⟩
  constructor
  · intro z E hE
    let n := D.profile z
    let X : GenX.InMap := P.paddedWith v n (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    let G₀ := familyResampled (P := P) (v := v) D z (initCol E)
    let t := P.scalarsWith n (D.seed z) G
    let t₀ := P.scalarsWith n (D.seed z) G₀
    let J := P.keep p k (cls P.mat P.tr k)
    change initCol E ∈ S.good z ∩ T z ∧
      E ∈ familyRestrict (P := P) (v := v) (p := p) D (.hybrid dead b) z (k+1) at hE
    have hE₀ := hE.1
    have hP : initCol G = G₀ := family_resampled_init D z E
    have hTime (j : Fin L) (hj : P.time j ≤ k) : t₀ j = t j := by
      change P.scalarsWith n (D.seed z) G₀ j = P.scalarsWith n (D.seed z) G j
      rw [← hP]
      exact window_scalars_prefix n (D.seed z) (Nat.le_succ k) G j hj
    have hCoef (a : ℕ) (ha : a ≤ k) : b a t₀ = b a t :=
      h.core.causal a (ha.trans_lt hk) _ _ (fun j hj => hTime j (hj.trans ha))
    have hInput (a : ℕ) (ha : a ≤ k) : GenX.xin X G₀ a = GenX.xin X G a := by
      rw [← hP,GenX.xin,GenX.xin,dite_eq_left ha,dite_eq_left (ha.trans (Nat.le_succ k))]
      rfl
    obtain ⟨hRow,hSpan⟩ := hS.1 z (initCol E) hE₀.1
    have hNew := hX z (initCol E) hE₀.2
    change GenX.xin X G₀ k = ∑ a ∈ J, b k t₀ a • GenX.xin X G₀ a at hNew
    have hLast := resGen_zero_innovation P.mat P.tr X E (G := G₀) rfl
      (fun a ha => ⟨(mem_retained_iff.1 ha).1,(mem_retained_iff.1 ha).2.1⟩)
      hNew
    refine ⟨?_,?_⟩
    · intro i
      apply append_embed_of_last (G i) t
      · have he : Fin.init (G i) = G₀ i := congrFun hP i
        rw [he]
        change G₀ i = P.embed p dead b k t (pick (P.pos p k) (G₀ i)) (pick (P.deadAt p dead k) (G₀ i))
        refine (hRow i).trans ?_
        funext a
        simp only [Program.embed]
        rw [show b a (P.scalarsWith (D.profile z) (D.seed z) G₀) = b a t from hCoef a.val a.isLt.le]
      · have hp : Fin.last k ∉ P.pos p (k+1) := by simp [Program.pos,hz]
        simp only [Program.embed,hp,hDlast,ite_false]
        have he := congrFun hLast i
        rw [GenX.colOf,dite_eq_left (Nat.lt_succ_self k)] at he
        change G i (Fin.last k) = _ at he
        simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,hCoef k le_rfl] at he
        rw [he]
        apply Finset.sum_congr rfl
        intro a ha
        have ha₁ := (mem_retained_iff.1 ha).1
        have ha₂ := ((mem_keep_iff_positive_of_memLp hB
          (fun j hj => h.lp _ hj) hk).1 ha).2.2
        have he : G₀ i ⟨a,ha₁⟩ = G i ⟨a,ha₁.trans (Nat.lt_succ_self k)⟩ :=
          (congrFun (congrFun hP i) ⟨a,ha₁⟩).symm
        have ha' : (⟨a,ha₁.trans (Nat.lt_succ_self k)⟩ : Fin (k+1)) ∈ P.pos p (k+1) :=
          Finset.mem_filter.2 ⟨mem_univ _,ha₂⟩
        rw [GenX.colOf,dite_eq_left ha₁,he,
          show picked (P.pos p (k+1)) (pick (P.pos p (k+1)) (G i)) a =
            G i ⟨a,ha₁.trans (Nat.lt_succ_self k)⟩ from picked_pick_of_mem _ _ _ ha']
        rfl
    · intro a ha hza hda
      have hh : GenX.xin X G₀ a = ∑ j ∈ P.keep p a (cls P.mat P.tr a), b a t₀ j • GenX.xin X G₀ j := by
        rcases Nat.lt_succ_iff_lt_or_eq.1 ha with h | he
        · exact hSpan a h hza hda
        · subst a
          exact hNew
      have ha' := Nat.le_of_lt_succ ha
      rw [hInput a ha',hCoef a ha'] at hh
      exact hh.trans (Finset.sum_congr rfl fun j hj => by
        rw [hInput j ((mem_retained_iff.1 hj).1.le.trans ha')])
  · intro c m hm ε hε
    apply family_resRate_mono hD _ (family_resRate_init hD (hS.2 c m hm ε hε))
    intro z E hE
    simp only [Set.mem_preimage,Set.mem_setOf_eq] at hE ⊢
    rw [← family_resampled_init D z E]
    apply hE.trans_eq
    apply winAvg_congr
    intro i _
    exact (dead_energy_append_no_dead hDlast c m (familyResampled (P := P) (v := v) D z E i)).symm

end TensorEngine.BorelFeedback.VarDim
