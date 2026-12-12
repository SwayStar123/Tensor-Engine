import TensorEngine.Proofs.BorelFeedback.VarDim.WindowFacts
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence
import TensorEngine.Proofs.BorelFeedback.VarDim.FamilyGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowRegression

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
  {P : Program C M L} {p : Scales} {v : Convention} {F : Filter (PosProfile C)}
  {D : WindowFamily C L} {q : StagePolicy L}

/-- Impose a finite tuple of measurable scalar deviations on an existing prefix event. -/
lemma family_stat_cutoff (hD : WindowRateAlgebra D) {ι : Type*} (J : Finset ι)
    (R : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k))
    (hR : ∀ z, MeasurableSet (R z))
    (f : ∀ z : D.Index, ι → (Fin (Width (D.profile z)) → Row k) → ℝ)
    (hf : ∀ z j, j ∈ J → Measurable (f z j)) (a : ι → ℝ)
    (ht : ∀ j ∈ J, ∀ δ > (0 : ℝ), familyResRate D (fun z =>
      R z ∩ {E | δ ≤ |f z j E-a j|})) (δ : ℝ) (hδ : 0 < δ) :
    ∃ S : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (S z) ∧ S z ⊆ R z) ∧ familyResRate D (fun z => R z \ S z) ∧
      ∀ z E, E ∈ S z → ∀ j ∈ J, |f z j E-a j| < δ := by
  let bad j (z : D.Index) := R z ∩ {E | δ ≤ |f z j E-a j|}
  let S (z : D.Index) := R z \ ⋃ j ∈ J, bad j z
  have hm j z (hj : j ∈ J) : MeasurableSet (bad j z) :=
    (hR z).inter (measurableSet_le measurable_const (((hf z j hj).sub measurable_const).abs))
  have hRare : familyResRate D (fun z => ⋃ j ∈ J, bad j z) := by
    exact family_rate_biUnion hD (fun z => Limits.weightLaw (Width (D.profile z)) k)
      J bad (fun i hi => ht i hi δ hδ)
  refine ⟨S,fun z => ⟨(hR z).diff (J.measurableSet_biUnion fun j hj => hm j z hj),Set.diff_subset⟩,?_,?_⟩
  · apply family_resRate_mono hD _ hRare
    intro z E hE
    by_contra hn
    exact hE.2 ⟨hE.1,hn⟩
  · intro z E hE j hj
    exact lt_of_not_ge fun hd => hE.2 (Set.mem_iUnion₂.2 ⟨j,hj,hE.1,hd⟩)

/-- Physical input and output coordinate arrays at the current family prefix. -/
def familyInput (D : WindowFamily C L) (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
  GenX.xin (P.paddedWith v (D.profile z) (D.seed z)) (familyResampled (P := P) (v := v) D z E)

def familyOutput (D : WindowFamily C L) (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
  GenX.colOf (familyResampled (P := P) (v := v) D z E)

/-- Put the padding multiplier on the Stein coefficient instead of the gate:
    the product with an unpadded gate then has a finite active-window limit. -/
def oppPad (z : D.Index) (a : ℕ) : ℝ :=
  √((Width (D.profile z) : ℝ) / (D.profile z).1 (P.normalizer v a)) / p.σ a

def familyGram (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) (a b : ℕ) : ℝ :=
  ip (familyInput (P := P) (v := v) D z E a) (familyInput (P := P) (v := v) D z E b)

def familyCross (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) (a b : ℕ) : ℝ :=
  oppPad (D := D) (P := P) (v := v) (p := p) z a *
    ip (familyOutput (P := P) (v := v) D z E a) (familyInput (P := P) (v := v) D z E b)

/-- Borel measurability of each physical finite input actually read at the current prefix. -/
lemma measurable_family_input (hB : P.jointBorel K) (hk : k < K) (z : D.Index) :
    Measurable (familyInput (P := P) (v := v) D z (k := k)) := by
  let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
  let G := familyResampled (P := P) (v := v) D z (k := k)
  have hX := measurable_clip_padded_with (v := v) hB (D.profile z) (D.seed z)
  have hG := measurable_family_resampled (v := v) D hB hk.le z
  have h : Measurable (fun E => GenX.xin (clipInput X K) (G E)) :=
    measurable_pi_iff.2 (fun a => GenX.measurable_xin_of hX hG a)
  convert h using 1
  funext E
  exact (clip_xin X hk (G E)).symm

lemma measurable_family_gram (hB : P.jointBorel K) (hk : k < K) (z : D.Index) (a b : ℕ) :
    Measurable (fun E : Fin (Width (D.profile z)) → Row k =>
      familyGram (D := D) (P := P) (v := v) z E a b) := by
  unfold familyGram ip
  exact (Finset.measurable_sum _ (fun i _ =>
    ((measurable_pi_apply i).comp ((measurable_pi_apply a).comp (measurable_family_input hB hk z))).mul
    ((measurable_pi_apply i).comp ((measurable_pi_apply b).comp (measurable_family_input hB hk z))))).div_const _

lemma measurable_family_cross (hB : P.jointBorel K) (hk : k < K) (z : D.Index) (a b : ℕ) :
    Measurable (fun E : Fin (Width (D.profile z)) → Row k =>
      familyCross (D := D) (P := P) (v := v) (p := p) z E a b) := by
  have hG := measurable_family_resampled (v := v) D hB hk.le z
  have hy (i : Fin (Width (D.profile z))) :
      Measurable (fun E : Fin (Width (D.profile z)) → Row k =>
        familyOutput (P := P) (v := v) D z E a i) := by
    unfold familyOutput GenX.colOf
    split_ifs
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply _).comp hG)
    · exact measurable_const
  unfold familyCross ip
  exact measurable_const.mul ((Finset.measurable_sum _ (fun i _ => (hy i).mul
    ((measurable_pi_apply i).comp ((measurable_pi_apply b).comp (measurable_family_input hB hk z))))).div_const _)

/-- Comparison of an actual retained Gram entry with its population Gram. -/
lemma family_gram_rate (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (hl : ActiveLimits P v p F K) (hk : k < K) (hb : FamilySeedRates P v p D q k)
    {a b : ℕ} (ha : a ≤ k) (hb' : b ≤ k) (hab : cls P.mat P.tr a = cls P.mat P.tr b)
    (ht : (P.inputClass a,fun t => windowSeedGate P p a t * windowSeedGate P p b t) ∈ SeedTests P p k) :
    ∀ δ > (0 : ℝ), familyResRate D (fun z =>
      familyRestrict (P := P) (p := p) (v := v) D q z k ∩ {E | δ ≤
        |familyGram (D := D) (P := P) (v := v) z E a b - popGram p.σ (P.freeze p) (P.pop p k).law a b|}) := by
  let R := fun z => familyRestrict (P := P) (p := p) (v := v) D q z k
  let μ := fun z => Limits.weightLaw (Width (D.profile z)) k
  let γ (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    winAvg ((D.profile z).1 (P.inputClass a)) fun i =>
      windowSeedGate P p a (G i,t) * windowSeedGate P p b (G i,t)
  let α := fun n => gramScale P v p n a
  let g₀ := popGram p.σ (P.freeze p) (P.pop p k).law a b
  have hγ : ∀ δ > (0 : ℝ), D.rate (fun z => μ z (R z ∩ {E | δ ≤ |γ z E - g₀|})) := by
    intro δ hδ
    simpa only [familyResRate,μ,R,γ,g₀,popGram,windowSeedGate_population] using hb _ ht δ hδ
  have h := family_rate_mul_scale hD hLift μ R α (hl.gram a (ha.trans_lt hk)) γ hγ
  have hEq z E : familyGram (D := D) (P := P) (v := v) z E a b = α (D.profile z)*γ z E := by
    exact padded_same_gram_scaled (D.profile z) (D.seed z) p _ ha hb' hab
      (hl.positive a (ha.trans_lt hk)).ne' (hl.sameScale a (ha.trans_lt hk) b (hb'.trans_lt hk) hab)
  intro δ hδ
  simpa only [familyResRate,hEq,one_mul] using h δ hδ

/-- Comparison of a normalized cross entry, retaining its directed Stein factor. -/
lemma family_cross_rate (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (hl : ActiveLimits P v p F K) (hk : k < K) (hb : FamilySeedRates P v p D q k)
    {a b : ℕ} (ha : a ∈ P.keep p k (oppClass P.mat P.tr k))
    (hb' : b ∈ insert k (P.keep p k (cls P.mat P.tr k))) :
    ∀ δ > (0 : ℝ), familyResRate D (fun z =>
      familyRestrict (P := P) (p := p) (v := v) D q z k ∩ {E | δ ≤
        |familyCross (D := D) (P := P) (v := v) (p := p) z E a b -
          p.γ k * crossGram p.σ (P.freeze p) (P.pop p k).law a b|}) := by
  let R := fun z => familyRestrict (P := P) (p := p) (v := v) D q z k
  let μ := fun z => Limits.weightLaw (Width (D.profile z)) k
  let γ (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
    let G := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith (D.profile z) (D.seed z) G
    winAvg ((D.profile z).1 (P.inputClass k)) fun i => eg (G i) a * windowSeedGate P p b (G i,t)
  let α := fun n => crossWeight P v p n k a
  let g₀ := crossGram p.σ (P.freeze p) (P.pop p k).law a b
  have ha₀ := (mem_retained_iff.1 ha).1
  have ha₁ := (mem_retained_iff.1 ha).2.1
  have hb₀ : b ≤ k := (Finset.mem_insert.1 hb').elim (fun e => e.le) (fun e => (mem_retained_iff.1 e).1.le)
  have hb₁ : cls P.mat P.tr b = cls P.mat P.tr k :=
    (Finset.mem_insert.1 hb').elim (fun e => by rw [e]) (fun e => (mem_retained_iff.1 e).2.1)
  obtain ⟨hmat,htr⟩ := (cls_eq_iff P.mat P.tr).1 hb₁
  have hIn : P.inputClass b = P.inputClass k := by simp [Program.inputClass,hmat,htr]
  have hNorm : P.normalizer v b = P.normalizer v k := by cases v <;> simp [Program.normalizer,hmat,hIn]
  have hγ : ∀ δ > (0 : ℝ), D.rate (fun z => μ z (R z ∩ {E | δ ≤ |γ z E - g₀|})) := by
    intro δ hδ
    simpa only [familyResRate,μ,R,γ,g₀,crossGram,windowSeedGate_population] using
      hb (P.inputClass k,fun t => eg t.1 a * windowSeedGate P p b t)
        (Or.inl ⟨rfl,Or.inr ⟨a,ha,b,hb',rfl⟩⟩) δ hδ
  have h := family_rate_mul_scale hD hLift μ R α (hl.cross k hk a ha₀ ha₁) γ hγ
  have hEq z E : familyCross (D := D) (P := P) (v := v) (p := p) z E a b = α (D.profile z)*γ z E := by
    have he (i : Fin (Width (D.profile z))) :
      familyOutput (P := P) (v := v) D z E a i =
        eg (familyResampled (P := P) (v := v) D z E i) a := by
      simp [familyOutput,GenX.colOf,eg,ha₀]
    refine (padded_cross_weighted_seed (D.profile z) (D.seed z) p
      (familyResampled (P := P) (v := v) D z E) (familyOutput (P := P) (v := v) D z E a)
      hb₀ hIn hNorm (hl.sameScale b (hb₀.trans_lt hk) k hk hb₁)
      (hl.positive k hk).ne' (hl.positive a (ha₀.trans hk)).ne').trans ?_
    apply congrArg (fun y => α (D.profile z) * y)
    apply winAvg_congr
    intro i _
    rw [he]
  intro δ hδ
  simpa only [familyResRate,hEq] using h δ hδ

/-- Terms in the same-orientation residual only read its retained Gram block. -/
lemma scaled_sqrt_q_tol (hL : ∀ j, MemLp (inp p.σ (P.freeze p) k j) 2 (P.pop p k).law)
    {ε : ℝ} (hε : 0 < ε) :
    let μ := (P.pop p k).law
    let J := P.keep p k (cls P.mat P.tr k)
    let Γ₀ := popGram p.σ (P.freeze p) μ
    ∃ δ > 0, ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a ∈ insert k J, ∀ b ∈ insert k J, |Γ a b-Γ₀ a b| < δ) →
      |√(qF J k Γ) - √(P.pivot p k)| < ε := by
  classical
  intro μ J Γ₀
  have hdet : detF J (gramExt (k+1) (gramRestr (k+1) Γ₀)) ≠ 0 := by
    rw [detF,gramMat_ext_restr J (fun j hj => Finset.mem_range.2
      ((mem_retained_iff.1 hj).1.trans (Nat.lt_succ_self k)))]
    exact (isUnit_det_gramMat_retained hL subset_rfl).ne_zero
  obtain ⟨δ,hδ,hTol⟩ := exists_delta_of_continuousAt (K := k+1) (F := fun Γ => √(qF J k Γ))
    (fun A B hAB => congrArg Real.sqrt (readsBelow_qF J (retained_subset_range _) A B hAB))
    (Real.continuous_sqrt.continuousAt.comp (continuousAt_qF J hdet k)) hε
  refine ⟨δ,hδ,fun Γ hΓ => ?_⟩
  let E (a b : ℕ) := if a ∈ insert k J ∧ b ∈ insert k J then Γ a b else Γ₀ a b
  have hd (a b : ℕ) (ha : a ∈ insert k J) (hb : b ∈ insert k J) : E a b = Γ a b :=
    if_pos ⟨ha,hb⟩
  have hg : gramMat E J = gramMat Γ J :=
    Matrix.ext fun a b => hd a b (Finset.mem_insert_of_mem a.property) (Finset.mem_insert_of_mem b.property)
  have hk₀ (a : ℕ) (ha : a ∈ J) : E a k = Γ a k :=
    hd a k (Finset.mem_insert_of_mem ha) (Finset.mem_insert_self _ _)
  have hsolve : solveMat E J (fun a => E a k) = solveMat Γ J (fun a => Γ a k) :=
    solveMat_congr (fun a ha b hb => hd a b (Finset.mem_insert_of_mem ha) (Finset.mem_insert_of_mem hb)) hk₀
  have hq : qF J k E = qF J k Γ := by
    unfold qF
    rw [hd k k (Finset.mem_insert_self _ _) (Finset.mem_insert_self _ _),hsolve]
    congr 1
    apply Finset.sum_congr rfl
    intro a _
    by_cases ha : a ∈ J
    · rw [hk₀ a ha]
    · rw [solveMat_of_not_mem ha,zero_mul,zero_mul]
  have he := hTol E (fun a _ b _ => by
    by_cases h : a ∈ insert k J ∧ b ∈ insert k J
    · rw [hd a b h.1 h.2]
      exact hΓ a h.1 b h.2
    · have h' : E a b = Γ₀ a b := if_neg h
      rw [h',sub_self,abs_zero]
      exact hδ)
  have heq : P.pivot p k = qF J k Γ₀ := qStar_eq_qF (mat := P.mat) (tr := P.tr) hL
  rw [hq, ← heq] at he
  exact he

/-- Tolerances for all the active regression entries on a positive prefix event. -/
lemma family_regression_seed_cutoff_on (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (h : WindowFacts P p q K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hb : FamilySeedRates P v p D q k)
    (R : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k))
    (hRm : ∀ z, MeasurableSet (R z))
    (hR : ∀ z, R z ⊆ familyRestrict (P := P) (v := v) (p := p) D q z k)
    (δ : ℝ) (hδ : 0 < δ) :
    let J := P.keep p k (cls P.mat P.tr k)
    let U := P.keep p k (oppClass P.mat P.tr k)
    let g₀ := popGram p.σ (P.freeze p) (P.pop p k).law
    let c₀ := crossGram p.σ (P.freeze p) (P.pop p k).law
    ∃ S : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (S z) ∧ S z ⊆ R z) ∧
      familyResRate D (fun z => R z \ S z) ∧
      ∀ z E, E ∈ S z →
        (∀ a b, (a ∈ insert k J ∧ b ∈ insert k J) ∨ (a ∈ U ∧ b ∈ U) →
          |familyGram (D := D) (P := P) (v := v) z E a b-g₀ a b| < δ) ∧
        (∀ a ∈ U, ∀ b ∈ insert k J,
          |familyCross (D := D) (P := P) (v := v) (p := p) z E a b-p.γ k*c₀ a b| < δ) := by
  intro J U g₀ c₀
  let I := insert k J
  let A := (I ×ˢ I) ∪ (U ×ˢ U)
  let B := U ×ˢ I
  let P₁ (z : D.Index) (j : ℕ × ℕ) (E : Fin (Width (D.profile z)) → Row k) :=
    familyGram (D := D) (P := P) (v := v) z E j.1 j.2
  let P₂ (z : D.Index) (j : ℕ × ℕ) (E : Fin (Width (D.profile z)) → Row k) :=
    familyCross (D := D) (P := P) (v := v) (p := p) z E j.1 j.2
  have hI (a : ℕ) (ha : a ∈ I) : a ≤ k ∧ cls P.mat P.tr a = cls P.mat P.tr k := by
    rcases Finset.mem_insert.1 ha with rfl | ha
    · exact ⟨le_rfl,rfl⟩
    · exact ⟨(mem_retained_iff.1 ha).1.le,(mem_retained_iff.1 ha).2.1⟩
  have hU (a : ℕ) (ha : a ∈ U) : a < k ∧ cls P.mat P.tr a = oppClass P.mat P.tr k :=
    ⟨(mem_retained_iff.1 ha).1,(mem_retained_iff.1 ha).2.1⟩
  have hA j (hj : j ∈ A) : j.1 ≤ k ∧ j.2 ≤ k ∧ cls P.mat P.tr j.1 = cls P.mat P.tr j.2 ∧
      (P.inputClass j.1,fun t => windowSeedGate P p j.1 t * windowSeedGate P p j.2 t) ∈ SeedTests P p k := by
    rcases Finset.mem_union.1 hj with hj | hj
    · obtain ⟨ha,hb⟩ := Finset.mem_product.1 hj
      obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 (hI _ ha).2
      exact ⟨(hI _ ha).1,(hI _ hb).1,(hI _ ha).2.trans (hI _ hb).2.symm,
        Or.inl ⟨by simp [Program.inputClass,hm,ht],Or.inl ⟨_,ha,_,hb,rfl⟩⟩⟩
    · obtain ⟨ha,hb⟩ := Finset.mem_product.1 hj
      obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 (hU _ ha).2
      refine ⟨(hU _ ha).1.le,(hU _ hb).1.le,(hU _ ha).2.trans (hU _ hb).2.symm,Or.inr
        ⟨?_,Or.inl ⟨_,ha,_,hb,rfl⟩⟩⟩
      cases h₁ : P.tr j.1 <;> cases h₂ : P.tr k <;>
        simp_all [Program.inputClass,Program.outputClass]
  obtain ⟨S₁,hS₁,hS₁t,h₁⟩ := family_stat_cutoff hD A R hRm P₁
    (fun z j _ => measurable_family_gram (h.borel) hk z j.1 j.2)
    (fun j => g₀ j.1 j.2) (fun j hj η hη => by
      obtain ⟨ha,hb',hab,hs⟩ := hA j hj
      exact family_resRate_mono hD (fun z => Set.inter_subset_inter_left _ (hR z))
        (family_gram_rate hD hLift hl hk hb ha hb' hab hs η hη)) δ hδ
  obtain ⟨S₂,hS₂,hS₂t,h₂⟩ := family_stat_cutoff hD B R hRm P₂
    (fun z j _ => measurable_family_cross (h.borel) hk z j.1 j.2)
    (fun j => p.γ k*c₀ j.1 j.2) (fun j hj η hη => by
      obtain ⟨ha,hb'⟩ := Finset.mem_product.1 hj
      exact family_resRate_mono hD (fun z => Set.inter_subset_inter_left _ (hR z))
        (family_cross_rate hD hLift hl hk hb ha hb' η hη)) δ hδ
  refine ⟨fun z => S₁ z ∩ S₂ z,fun z => ⟨(hS₁ z).1.inter (hS₂ z).1,
      Set.inter_subset_left.trans (hS₁ z).2⟩,?_,?_⟩
  · apply family_resRate_mono hD _ (family_resRate_union hD hS₁t hS₂t)
    intro z E hE
    by_cases hE₁ : E ∈ S₁ z
    · exact Or.inr ⟨hE.1,fun hE₂ => hE.2 ⟨hE₁,hE₂⟩⟩
    · exact Or.inl ⟨hE.1,hE₁⟩
  · rintro z E ⟨hE₁,hE₂⟩
    refine ⟨fun a b h => h₁ z E hE₁ (a,b) (Finset.mem_union.2 (h.imp
      Finset.mem_product.2 Finset.mem_product.2)),fun a ha b hb' =>
        h₂ z E hE₂ (a,b) (Finset.mem_product.2 ⟨ha,hb'⟩)⟩

/-- Regression estimates are expressed in unpadded gate units on the opposite block. -/
def familyRegCoef (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) :=
  coefF P.mat P.tr p.σ (P.freeze p) (P.pop p k).law
    (familyGram (D := D) (P := P) (v := v) z E)
    (familyCross (D := D) (P := P) (v := v) (p := p) z E)

def referenceRegCoef (P : Program C M L) (p : Scales) (k : ℕ) :=
  regCoef P.mat P.tr p.σ (P.freeze p) (P.pop p k).law (P.coef p k) (P.stein p k)

/-- The same regression cutoff controls the fluctuation moments and the bias. -/
lemma family_frame_regression_cutoff (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (h : WindowFacts P p q K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hb : FamilySeedRates P v p D q k)
    {η : ℝ} (T : FamilyFrameWindow D P v p q k η)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ S : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (S z) ∧ S z ⊆ T.event z) ∧
      familyResRate D (fun z => T.event z \ S z) ∧
      ∀ z E, E ∈ S z →
        dist (familyRegCoef (D := D) (P := P) (v := v) (p := p) z E)
          (referenceRegCoef P p k) < ε ∧
        |gsNrm (cls P.mat P.tr) (familyInput (P := P) (v := v) D z E) k -
          √(P.pivot p k)| < ε := by
  let μ := (P.pop p k).law
  let J := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let c₀ := crossGram p.σ (P.freeze p) μ
  let Γ₀ := popGram p.σ (P.freeze p) μ
  let Ξ₀ (a b : ℕ) := p.γ k*c₀ a b
  have hL := h.lp _ hk
  have hI (a b : ℕ) : Integrable (fun u => eg u a * inp p.σ (P.freeze p) k b u) μ :=
    by
    have hm := measurable_eg k a
    have hE : MemLp (eg (k := k) · a) 2 μ :=
      (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).2
        ((h.moments _ hk.le).integrable (hm.pow_const 2).aestronglyMeasurable
          (by simpa only [sq] using (polyBounded_eg (k := k) a).mul (polyBounded_eg (k := k) a)))
    exact hE.integrable_mul (hL b)
  have hc := scaled_coefF_population (mat := P.mat) (tr := P.tr) (γ := p.γ) hI
  obtain ⟨δ₁,hδ₁,h₁⟩ := scaled_coefficient_tol (mat := P.mat) (tr := P.tr) hL Ξ₀ hε
  obtain ⟨δ₂,hδ₂,h₂⟩ := scaled_sqrt_q_tol (P := P) (p := p) hL hε
  obtain ⟨S,hS,hSR,hCut⟩ := family_regression_seed_cutoff_on hD hLift h hl hk hb T.event T.measurable T.subset
    (min δ₁ δ₂) (lt_min hδ₁ hδ₂)
  refine ⟨S,hS,hSR,fun z E hE => ?_⟩
  let x := familyInput (P := P) (v := v) D z E
  let Γ := familyGram (D := D) (P := P) (v := v) z E
  let Ξ := familyCross (D := D) (P := P) (v := v) (p := p) z E
  obtain ⟨hΓ,hΞ⟩ := hCut z E hE
  refine ⟨?_,?_⟩
  · have he := h₁ Γ Ξ (fun a b hab => (hΓ a b hab).trans_le (min_le_left _ _))
      (fun a ha b hb => (hΞ a ha b hb).trans_le (min_le_left _ _))
    change dist (coefF P.mat P.tr p.σ (P.freeze p) μ Γ Ξ)
      (coefF P.mat P.tr p.σ (P.freeze p) μ Γ₀ Ξ₀) < ε at he
    rw [show coefF P.mat P.tr p.σ (P.freeze p) μ Γ₀ Ξ₀ = referenceRegCoef P p k from hc] at he
    exact he
  · have hgood := T.frame z E ((hS z).2 hE)
    have hs := gsNrm_sq_eq_qF (SX := J) (cls P.mat P.tr) x
      (fun j hj => ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩)
      hgood.sameSpan hgood.sameUnit
    have he : gsNrm (cls P.mat P.tr) x k = √(qF J k Γ) := by
      change gsNrm (cls P.mat P.tr) x k ^ 2 = qF J k Γ at hs
      rw [← hs]
      exact (Real.sqrt_sq (show 0 ≤ gsNrm (cls P.mat P.tr) x k from Real.sqrt_nonneg _)).symm
    rw [he]
    exact h₂ Γ (fun a ha b hb => (hΓ a b (Or.inl ⟨ha,hb⟩)).trans_le (min_le_right _ _))

/-- The same estimates apply to the positive-density support with its stronger event. -/
lemma family_regression_cutoff (hD : WindowRateAlgebra D) (hLift : ProfileRatesLift F D)
    (h : WindowFacts P p q K) (hl : ActiveLimits P v p F K) (hk : k < K)
    (hb : FamilySeedRates P v p D q k) (T : FamilyPositiveWindow D P v p q k)
    (ε : ℝ) (hε : 0 < ε) :
    ∃ S : ∀ z : D.Index, Set (Fin (Width (D.profile z)) → Row k),
      (∀ z, MeasurableSet (S z) ∧ S z ⊆ T.event z) ∧
      familyResRate D (fun z => T.event z \ S z) ∧
      ∀ z E, E ∈ S z →
        dist (familyRegCoef (D := D) (P := P) (v := v) (p := p) z E)
          (referenceRegCoef P p k) < ε ∧
        |gsNrm (cls P.mat P.tr) (familyInput (P := P) (v := v) D z E) k -
          √(P.pivot p k)| < ε := by
  let T' : FamilyFrameWindow D P v p q k (1/2) :=
    ⟨T.event,T.measurable,T.subset,T.rare,fun z E he => by
      obtain ⟨hX,hU,hC,hD,_,_⟩ := T.fullBasis z E he
      exact ⟨hX,hU,hC,hD⟩,
      T.leverage,fun z E he _ => (T.fullBasis z E he).2.2.2.2.1⟩
  exact family_frame_regression_cutoff hD hLift h hl hk hb T' ε hε

end TensorEngine.BorelFeedback.VarDim
