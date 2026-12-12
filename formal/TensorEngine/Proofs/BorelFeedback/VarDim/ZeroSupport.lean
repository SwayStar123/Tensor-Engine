import TensorEngine.Proofs.BorelFeedback.VarDim.DeadWindowResidual
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveEventGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowZeroAppend
import TensorEngine.Proofs.BorelFeedback.VarDim.ZeroRegressionCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.ExactWindowSupport
import TensorEngine.Proofs.Programs.Measurable.ZeroInnovation
import TensorEngine.Proofs.BorelFeedback.VarDim.FamilyGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {F : Filter (PosProfile C)} {v : Convention} {p : Scales} {q : StagePolicy L} {D : WindowFamily C L}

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

set_option maxHeartbeats 3200000 in
/-- On the next rank event the empirical retained normal equations give the
    missing row. The appended linear map stays close in the same operator norm. -/
lemma family_restricted_zero_reconstruction (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (h : Valid P p .restricted K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hz : P.pivot p k = 0)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) .restricted k)
    (hb : FamilySeedRates P v p D .restricted k) :
    ∃ S' : WindowSupportFor (D := D) P v p .restricted (k+1),
      ReconstructionFor (D := D) P v p .restricted S' := by
  let dead : Set ℕ := Set.univ
  let J := P.keep p k (cls P.mat P.tr k)
  let Z := P.deadAt p dead k
  let Z' := P.deadAt p dead (k+1)
  let P₀ := P.pos p k
  let P₁ := P.pos p (k+1)
  let R := selectedPrefix P₀ P₁
  let hDlast : Fin.last k ∈ Z' := by simp [Z',dead,Program.deadAt,hz]
  let A₀ := P.surrogate p dead k
  let A₁ := P.surrogate p dead (k+1)
  have hB := valid_jointBorel h
  obtain ⟨S,hS⟩ := hs.1
  obtain ⟨U,hU,hUr,hCut⟩ := family_zero_coefficient_cutoff hD hLift h hl hk hb S 1 one_pos
  let S₀ := family_support_refine hD S U (fun z => (hU z).1) hUr
  let S' := family_zero_support hD hB hk hz S₀
  obtain ⟨A,hAm,hAD,hRe,hAr⟩ := hS
  let x (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    familyInput (P := P) (v := v) D z E
  let a (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) := cReg (x z E) J k
  let V (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    A z (fun i => GenX.restrRow (Nat.sub_le k 1) (E i))
  let A' (z : D.Index) (E : Fin (Width (D.profile z)) → Row ((k+1)-1)) :=
    zeroAppendMap P p dead k hDlast (V z E) (a z E)
  have hmV (z : D.Index) : Measurable (V z) :=
    (hAm z).comp (measurable_pi_iff.2 fun i => (GenX.measurable_restrRow _).comp (measurable_pi_apply i))
  have hmA (z : D.Index) : Measurable (a z) := by
    have hx (j : ℕ) : Measurable (fun E => x z E j) :=
      (measurable_pi_apply j).comp (measurable_family_input hB hk z)
    exact measurable_pi_iff.2 fun j =>
      measurable_solveOn hx (fun l => measurable_ip (hx l) (hx k)) J j
  refine ⟨S',⟨A',fun z => (continuous_zeroAppendMap hDlast).measurable.comp ((hmV z).prodMk (hmA z)),
    fun z E => zeroAppendMap_blockDiagonal hDlast (hAD z (fun i => GenX.restrRow (Nat.sub_le k 1) (E i))) (a z E),?_,?_⟩⟩
  · intro z E hE i
    let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    let G₀ := familyResampled (P := P) (v := v) D z (initCol E)
    let u := pick P₁ (G i)
    let u₀ := pick P₀ (G₀ i)
    let V₀ := V z (initCol E)
    have hP : initCol G = G₀ := family_resampled_init D z E
    change initCol E ∈ S.good z ∩ U z ∧
      E ∈ familyRestrict (P := P) (v := v) (p := p) D .restricted z (k+1) at hE
    have hE₀ := hE.1
    have hInput (l : ℕ) (hl : l ≤ k) : GenX.xin X G₀ l = GenX.xin X G l := by
      rw [← hP,GenX.xin,GenX.xin,dite_eq_left hl,dite_eq_left (hl.trans (Nat.le_succ k))]
      rfl
    have hRank : familyRankRows (P := P) (p := p) (v := v) D z G := hE.2
    obtain ⟨b,hb⟩ := hRank k k.lt_succ_self hz
    have hspan : x z (initCol E) k = ∑ j ∈ J, b j • x z (initCol E) j := by
      change GenX.xin X G₀ k = ∑ j ∈ J, b j • GenX.xin X G₀ j
      rw [hInput k le_rfl,hb]
      exact Finset.sum_congr rfl fun j hj => by rw [hInput j (mem_retained_iff.1 hj).1.le]
    have hX := cReg_recovers_input (hCut z (initCol E) hE₀.2).1 b hspan
    have hLast := resGen_zero_innovation P.mat P.tr X E (G := G₀) rfl
      (fun a ha => ⟨(mem_retained_iff.1 ha).1,(mem_retained_iff.1 ha).2.1⟩) hX
    have hRow := hRe z (initCol E) hE₀.1 i
    have hDead₀ : pick Z (G₀ i) = V₀ u₀ :=
      (congrArg (pick Z) hRow).trans (pick_window_embed_dead _ _ _)
    have hROld : R u = u₀ := by
      unfold u₀
      rw [← show Fin.init (G i) = G₀ i from congrFun hP i]
      exact selectedPrefix_pick (Nat.le_succ k) P₀ P₁ (fun j hj => by simpa [P₀,P₁,Program.pos] using hj) (G i)
    have hDead : pick Z' (G i) = A' z (fun j => GenX.restrRow (Nat.sub_le (k+1) 1) (E j)) u := by
      change pick Z' (G i) = zeroAppendMap P p dead k hDlast V₀ (a z (initCol E)) u
      funext ℓ
      obtain ⟨j,rfl⟩ := (Fintype.equivFin ↑Z').surjective ℓ
      by_cases hj : j.val = Fin.last k
      · have he : j = ⟨Fin.last k,hDlast⟩ := Subtype.ext hj
        subst j
        rw [zeroAppendMap_last]
        have he := congrFun hLast i
        simp only [pick,Equiv.symm_apply_apply]
        change G i (Fin.last k) = _
        rw [GenX.colOf,dite_eq_left (Nat.lt_succ_self k)] at he
        change G i (Fin.last k) = _ at he
        rw [he]
        simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
        apply Finset.sum_congr rfl
        intro l hl
        have hlt := (mem_retained_iff.1 hl).1
        have hp := ((mem_keep_iff_positive_of_memLp hB (fun j hj => valid_population_inp_memLp h hj) hk).1 hl).2.2
        have hpos : (⟨l,hlt.trans (Nat.lt_succ_self k)⟩ : Fin (k+1)) ∈ P₁ :=
          Finset.mem_filter.2 ⟨mem_univ _,hp⟩
        have he : G₀ i ⟨l,hlt⟩ = G i ⟨l,hlt.trans (Nat.lt_succ_self k)⟩ :=
          (congrFun (congrFun hP i) ⟨l,hlt⟩).symm
        rw [GenX.colOf,dite_eq_left hlt,he,show picked P₁ u l = _ from picked_pick_of_mem _ _ _ hpos]
      · have hlt : j.val.val < k := by
          by_contra! hn
          exact hj (Fin.ext (le_antisymm (Nat.le_of_lt_succ j.val.isLt) hn))
        let j₀ : ↑Z := ⟨⟨j.val.val,hlt⟩,by simpa [Z,Z',Program.deadAt] using j.property⟩
        have hn : Fintype.equivFin ↑Z' j ≠ Fintype.equivFin ↑Z' ⟨Fin.last k,hDlast⟩ := fun h =>
          hj (congrArg Subtype.val ((Fintype.equivFin ↑Z').injective h))
        rw [zeroAppendMap_old hDlast _ _ _ _ hn,selectedPrefix_at_mem _ _ j j₀ rfl,hROld,← hDead₀]
        simp only [pick,Equiv.symm_apply_apply]
        exact congrFun (congrFun hP i) j₀.val
    dsimp only
    erw [← hDead]
    exact (embed_all_picks _ _ _).symm
  · intro ε hε
    obtain ⟨T,hT,hTr,hCut'⟩ := family_zero_coefficient_cutoff hD hLift h hl hk hb S (ε/2) (half_pos hε)
    have hRare := family_resRate_init hD (family_resRate_union hD
      (family_resRate_union hD S.rare hTr) (hAr (ε/2) (half_pos hε)))
    apply family_resRate_mono hD _ hRare
    intro z E hE
    have hR₀ := family_restrict_init D z hE.1
    by_cases he : initCol E ∈ S.good z
    · by_cases ht' : initCol E ∈ T z
      · right
        refine ⟨hR₀,?_⟩
        have hErr : ε ≤ ‖zeroAppendMap P p dead k hDlast (V z (initCol E)) (a z (initCol E)) -
            A₁‖ := hE.2
        unfold A₁ at hErr
        rw [← zeroAppendMap_surrogate hDlast] at hErr
        have hBnd := hErr.trans (zeroAppendMap_sub_norm_le hDlast _ _ _ _)
        have hSmall := (hCut' z (initCol E) ht').2
        change ε/2 ≤ ‖V z (initCol E)-A₀‖
        change ε ≤ ‖V z (initCol E)-A₀‖ +
          ∑ i ∈ J, |a z (initCol E) i - P.coef p k i| at hBnd
        change (∑ i ∈ J, |a z (initCol E) i - P.coef p k i|) < ε/2 at hSmall
        linarith only [hBnd,hSmall]
      · exact Or.inl (Or.inr ⟨he,ht'⟩)
    · exact Or.inl (Or.inl ⟨hR₀,he⟩)

/-- A designated dead coordinate is kept free. Its moment error is the sum
    of the already controlled old free-slot errors and the appended Gaussian error. -/
lemma family_dead_zero_reconstruction {dead : Set ℕ} {b : Coefficients L}
    (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D) (hClose : WindowOrderClosure D)
    (h : Valid P p (.hybrid dead b) K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hz : P.pivot p k = 0) (hd : k ∈ dead)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) (.hybrid dead b) k)
    (hb : FamilySeedRates P v p D (.hybrid dead b) k) :
    ∃ S' : WindowSupportFor (D := D) P v p (.hybrid dead b) (k+1),
      ReconstructionFor (D := D) P v p (.hybrid dead b) S' := by
  obtain ⟨S,hS⟩ := hs.1
  have hB := valid_jointBorel h
  obtain ⟨T,hT⟩ := family_frame_window_event_of_seeds hD hLift h.facts hl hk
    (by norm_num : (0 : ℝ) < 1/2) S hS hb
  let S' := family_zero_support hD hB hk hz S
  let J := featureJ P p k
  have hJ (a : ℕ) (ha : a ∈ J) : 0 < P.pivot p a :=
    ((mem_keep_iff_positive_of_memLp hB (fun i hi => valid_population_inp_memLp h hi) hk).1 ha).2.2
  have hDead : Fin.last k ∈ P.deadAt p dead (k+1) := by simp [Program.deadAt,hz,hd]
  refine ⟨S',?_⟩
  constructor
  · intro z E hE
    let n := D.profile z
    let X : GenX.InMap := P.paddedWith v n (D.seed z)
    let G := familyResampled (P := P) (v := v) D z E
    let G₀ := familyResampled (P := P) (v := v) D z (initCol E)
    let t := P.scalarsWith n (D.seed z) G
    let t₀ := P.scalarsWith n (D.seed z) G₀
    have hP : initCol G = G₀ := family_resampled_init D z E
    have hTime (j : Fin L) (hj : P.time j ≤ k) : t₀ j = t j := by
      change P.scalarsWith n (D.seed z) G₀ j = P.scalarsWith n (D.seed z) G j
      rw [← hP]
      exact window_scalars_prefix n (D.seed z) (Nat.le_succ k) G j hj
    have hCoef (a : ℕ) (ha : a < k) : b a t₀ = b a t :=
      h.1.causal a (ha.trans hk) _ _ (fun j hj => hTime j (hj.trans ha.le))
    have hInput (a : ℕ) (ha : a ≤ k) : GenX.xin X G₀ a = GenX.xin X G a := by
      rw [← hP,GenX.xin,GenX.xin,dite_eq_left ha,dite_eq_left (ha.trans (Nat.le_succ k))]
      rfl
    change initCol E ∈ S.good z ∧
      E ∈ familyRestrict (P := P) (v := v) (p := p) D (.hybrid dead b) z (k+1) at hE
    obtain ⟨hRow,hSpan⟩ := hS.1 z (initCol E) hE.1
    refine ⟨?_,?_⟩
    · intro i
      apply append_embed_of_last (G i) t
      · rw [show Fin.init (G i) = G₀ i from congrFun hP i]
        refine (hRow i).trans ?_
        funext j
        simp only [Program.embed]
        erw [hCoef j.val j.isLt]
      · have hPos : Fin.last k ∉ P.pos p (k+1) := by simp [Program.pos,hz]
        simp only [Program.embed,hPos,hDead,ite_false,ite_true]
        exact (picked_pick_of_mem _ _ _ hDead).symm
    · intro a ha hza hda
      have ha' : a < k := by
        rcases Nat.lt_succ_iff_lt_or_eq.1 ha with hh | he
        · exact hh
        · exact (hda (he.symm ▸ hd)).elim
      have hh := hSpan a ha' hza hda
      change GenX.xin X G₀ a = ∑ j ∈ P.keep p a (cls P.mat P.tr a), b a t₀ j • GenX.xin X G₀ j at hh
      rw [hInput a ha'.le,hCoef a ha'] at hh
      exact hh.trans (Finset.sum_congr rfl fun j hj => by rw [hInput j ((mem_retained_iff.1 hj).1.trans ha').le])
  · intro c m hm ε hε
    have hOld := family_resRate_init hD (hS.2 c m hm (ε/2) (half_pos hε))
    have hNew := family_dead_last_rate hD hLift hClose h hl hk hz hs hb T (2*m) (by omega) (ε/2) (half_pos hε)
    apply family_resRate_mono hD _ (family_resRate_union hD hOld hNew)
    intro z E hE
    let n := D.profile z
    let G := familyResampled (P := P) (v := v) D z E
    let G₀ := familyResampled (P := P) (v := v) D z (initCol E)
    let old (i : Fin (Width n)) :=
      ∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
        |G₀ i j - picked (P.deadAt p dead k) (P.surrogate p dead k (pick (P.pos p k) (G₀ i))) j|^(2*m) else 0
    let new (i : Fin (Width n)) :=
      if P.outputClass k = c then |deadLastError (D := D) (P := P) (p := p) (v := v) z E i|^(2*m) else 0
    have hEq (i : Fin (Width n)) :
        (∑ j ∈ P.deadAt p dead (k+1), if P.outputClass j = c then
          |G i j - picked (P.deadAt p dead (k+1)) (P.surrogate p dead (k+1)
            (pick (P.pos p (k+1)) (G i))) j|^(2*m) else 0) = old i + new i := by
      rw [newest_dead_energy hDead hJ]
      change _ = old i + new i
      unfold old new deadLastError
      have hinit : Fin.init (G i) = G₀ i := congrFun (family_resampled_init D z E) i
      rw [← hinit]
    change ε ≤ winAvg (n.1 c) _ at hE
    have hSum : ε ≤ winAvg (n.1 c) old + winAvg (n.1 c) new := by
      rw [← winAvg_add_window]
      apply hE.trans_eq
      exact winAvg_congr _ fun i _ => hEq i
    by_cases hOld' : ε/2 ≤ winAvg (n.1 c) old
    · exact Or.inl hOld'
    · right
      refine ⟨Set.mem_univ _,?_⟩
      have he : ε/2 ≤ winAvg (n.1 c) new := by linarith [lt_of_not_ge hOld']
      by_cases hc : P.outputClass k = c
      · simp only [new,hc,ite_true] at he
        rw [hc]
        exact he
      · simp only [new,hc,ite_false,winAvg_const (n.2 c) (le_outerWidth n.1 c)] at he
        linarith

/-- At a zero pivot only the support and reconstruction certificate needs a new argument.
    The index supplies the actual seed; the null laws and surrogate refer to the one reference program. -/
lemma active_zero_support (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (hClose : WindowOrderClosure D)
    (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hz : P.pivot p k = 0)
    (hs : FamilyInvariant (D := D) P v p (fun _ => PolyBounded) q k)
    (hb : FamilySeedRates P v p D q k) :
    ∃ S : WindowSupportFor (D := D) P v p q (k+1),
      ReconstructionFor (D := D) P v p q S := by
  cases q with
  | restricted => exact family_restricted_zero_reconstruction hD hLift h hl hk hz hs hb
  | hybrid dead b =>
    by_cases hd : k ∈ dead
    · exact family_dead_zero_reconstruction hD hLift hClose h hl hk hz hd hs hb
    · exact family_live_zero_reconstruction hD h.facts hk hz hd hs

end TensorEngine.BorelFeedback.VarDim
