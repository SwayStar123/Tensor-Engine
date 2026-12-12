import TensorEngine.Proofs.BorelFeedback.VarDim.WindowFacts
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.PositiveWindow
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassAppend
import TensorEngine.Proofs.BorelFeedback.VarDim.RetainedProjection

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

variable {P v p F} {q : StagePolicy L} {D : WindowFamily C L}

/-- Class marginal null-set avoidance is inherited on unchanged blocks and extended by
    a nondegenerate one-coordinate section on the output block. -/
lemma family_positive_window_ac (h : WindowFacts P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p q k} (T : FamilyPositiveWindow D P v p q k)
    (hT : ∀ n, T.event n ⊆ S.good n) (n : D.Index) (c : C) :
    RestrictedAC (Limits.weightLaw (Width (D.profile n)) (k+1)) (classPosLaw P p (k+1) c)
      (initCol ⁻¹' T.event n)
      (fun i : {i : Fin (Width (D.profile n)) // i.val < (D.profile n).1 c} => fun E =>
        pick (classPos P p (k+1) c) (familyResampled (P := P) (v := v) D n E i.val)) := by
  have hB := h.borel
  by_cases hc : P.outputClass k = c
  · let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
    let X' : GenX.InMap := clipInput X K
    let J := sameBasis P p k
    let U := oppBasis P p k
    let I := {i : Fin (Width (D.profile n)) // i.val < (D.profile n).1 c}
    let μ := classPosLaw P p k c
    have hX : GenX.Meas X' := measurable_clip_padded_with (v := v) hB (D.profile n) (D.seed n)
    have hOld : GenX.resGen P.mat P.tr X' (n := Width (D.profile n)) k = GenX.resGen P.mat P.tr X k :=
      clip_resampling _ _ X K (Width (D.profile n)) k hk.le
    have hNew : GenX.resGen P.mat P.tr X' (n := Width (D.profile n)) (k+1) = familyResampled (P := P) (v := v) D n :=
      clip_resampling _ _ X K (Width (D.profile n)) (k+1) (Nat.succ_le_iff.2 hk)
    have hXin (E : Fin (Width (D.profile n)) → Row k) : GenX.xin X' (GenX.resGen P.mat P.tr X' k E) =
        GenX.xin X (GenX.resGen P.mat P.tr X k E) := by rw [hOld]; exact clip_xin X hk _
    have hGood (E : Fin (Width (D.profile n)) → Row k) (hE : E ∈ T.event n) : GoodPrefix P.mat P.tr X' J U E := by
      simpa only [GoodPrefix,hXin] using T.fullBasis n E hE
    have hJ : ∀ j ∈ J, j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
      fun j hj => ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩
    have hU : ∀ j ∈ U, j < k ∧ cls P.mat P.tr j = oppClass P.mat P.tr k :=
      fun j hj => ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩
    let Proj := pick (classPos P p k c)
    have hmP : Measurable Proj := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    have hAC : RestrictedAC (Limits.weightLaw (Width (D.profile n)) k) μ (T.event n)
        (fun i : I => fun E => Proj (GenX.resGen P.mat P.tr X' k E i.val)) := by
      intro B hBm hz i
      rw [hOld]
      apply measure_mono_null _ (S.ac n c B hBm hz i)
      rintro E ⟨hE,hMem⟩
      exact ⟨hT n hE,hMem⟩
    intro B hBm hz i
    let split := classPositiveSplit (P := P) (p := p) hp hc
    let C' := split.symm ⁻¹' B
    have hCm : MeasurableSet C' := hBm.preimage split.symm.measurable
    have hC : (μ.prod (gaussianReal 0 1)) C' = 0 := by
      apply (class_append_sameNull hB hk hp hc).2
      rw [Measure.map_apply split.measurable hCm]
      have he : split ⁻¹' C' = B := by
        ext x
        exact (congrArg (· ∈ B) (split.symm_apply_apply x)).to_iff
      rw [he]
      exact hz
    apply measure_mono_null _ (resGen_projected_ac_succ hX (T.measurable n) hJ hU hGood
      hmP (fun i : I => i.val) hAC hCm hC i)
    rintro E ⟨hE,hMem⟩
    refine ⟨hE,?_⟩
    let u := familyResampled (P := P) (v := v) D n E i.val
    change (Proj (Fin.init (GenX.resGen P.mat P.tr X' (k+1) E i.val)),
      GenX.resGen P.mat P.tr X' (k+1) E i.val (Fin.last k)) ∈ C'
    rw [hNew]
    change (Proj (Fin.init u),u (Fin.last k)) ∈ C'
    rw [← classPositiveSplit_pick hp hc u]
    change split.symm (split (pick (classPos P p (k+1) c) u)) ∈ B
    rw [split.symm_apply_apply]
    exact hMem
  · have hn : ¬ (0 < P.pivot p k ∧ P.outputClass k = c) := fun h => hc h.2
    let lift := carryClassPos (P := P) (p := p) c hn
    have hm : Measurable lift := measurable_pi_iff.2 fun _ => measurable_pi_apply _
    intro B hBm hz i
    let C' := lift ⁻¹' B
    have hCm : MeasurableSet C' := hBm.preimage hm
    have hC : classPosLaw P p k c C' = 0 := by
      rw [← Measure.map_apply hm hBm, classPosLaw_carry hB hk c hn]
      exact hz
    let B₀ := S.good n ∩ {E | pick (classPos P p k c) (familyResampled (P := P) (v := v) D n E i.val) ∈ C'}
    have h0 : Limits.weightLaw (Width (D.profile n)) k B₀ = 0 := S.ac n c C' hCm hC i
    have hMap := Measure.le_map_apply (μ := Limits.weightLaw (Width (D.profile n)) (k+1))
      (measurable_initCol (Width (D.profile n)) k).aemeasurable B₀
    rw [weightLaw_map_initCol,h0,le_zero_iff] at hMap
    apply measure_mono_null _ hMap
    rintro E ⟨ht,hb⟩
    refine ⟨hT n ht,?_⟩
    change lift (pick (classPos P p k c) (familyResampled (P := P) (v := v) D n (initCol E) i.val)) ∈ B
    rw [← family_resampled_init]
    let u := familyResampled (P := P) (v := v) D n E i.val
    change carryClassPos (P := P) (p := p) c hn (pick (classPos P p k c) (Fin.init u)) ∈ B
    rw [pick_init_carry c hn]
    exact hb

/-- A positive step keeps the earlier Borel event and intersects the next rank event. -/
def family_positive_extended_support (hD : WindowRateAlgebra D) (h : WindowFacts P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p q k} (T : FamilyPositiveWindow D P v p q k)
    (hT : ∀ n, T.event n ⊆ S.good n) : WindowSupportFor (D := D) P v p q (k+1) := by
  let A (n : D.Index) := initCol ⁻¹' T.event n ∩ familyRestrict (P := P) (v := v) (p := p) D q n (k+1)
  have hB := h.borel
  refine ⟨A,fun n => ((measurable_initCol (Width (D.profile n)) k) (T.measurable n)).inter
    (measurableSet_family_restrict D hB (Nat.succ_le_iff.2 hk) n),
    fun _ => Set.inter_subset_right,?_,?_⟩
  · apply family_resRate_mono hD _ (family_resRate_init hD T.rare)
    intro n E hE
    exact ⟨family_restrict_init D n hE.1,fun hn => hE.2 ⟨hn,hE.1⟩⟩
  · intro n c N hN h0 i
    apply measure_mono_null _ (family_positive_window_ac h hk hp T hT n c N hN h0 i)
    rintro E ⟨⟨he,_⟩,hi⟩
    exact ⟨he,hi⟩

/-- The exact part of hybrid reconstruction is preserved under a newly live coordinate. -/
lemma family_positive_hybrid_exact_reconstruction {dead : Set ℕ} {b : Coefficients L}
    (hD : WindowRateAlgebra D) (h : WindowFacts P p (.hybrid dead b) K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p (.hybrid dead b) k} (hS : ReconstructionFor (D := D) P v p (.hybrid dead b) S)
    (T : FamilyPositiveWindow D P v p (.hybrid dead b) k) (hT : ∀ n, T.event n ⊆ S.good n) :
    let S' := family_positive_extended_support hD h hk hp T hT
    ∀ n E, E ∈ S'.good n →
      let G := familyResampled (P := P) (v := v) D n E
      let t := P.scalarsWith (D.profile n) (D.seed n) G
      let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
      (∀ i, G i = P.embed p dead b (k+1) t (pick (P.pos p (k+1)) (G i)) (pick (P.deadAt p dead (k+1)) (G i))) ∧
        ∀ j < k+1, P.pivot p j = 0 → j ∉ dead →
          GenX.xin X G j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), b j t a • GenX.xin X G a := by
  intro S' n E hE
  let G := familyResampled (P := P) (v := v) D n E
  let G₀ := familyResampled (P := P) (v := v) D n (initCol E)
  let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
  let t := P.scalarsWith (D.profile n) (D.seed n) G
  let t₀ := P.scalarsWith (D.profile n) (D.seed n) G₀
  have hEq : initCol G = G₀ := family_resampled_init D n E
  have hOld : initCol E ∈ S.good n := hT n hE.1
  have he (a : ℕ) (ha : a ≤ k) : GenX.xin X G₀ a = GenX.xin X G a := by
    rw [← hEq,GenX.xin,GenX.xin,dite_eq_left ha,dite_eq_left (ha.trans (Nat.le_succ k))]
    rfl
  have ht (j : Fin L) (hj : P.time j ≤ k) : t₀ j = t j := by
    change P.scalarsWith (D.profile n) (D.seed n) G₀ j = P.scalarsWith (D.profile n) (D.seed n) G j
    rw [← hEq]
    exact window_scalars_prefix (D.profile n) (D.seed n) (Nat.le_succ k) G j hj
  have hb (a : ℕ) (ha : a < k) : b a t₀ = b a t :=
    h.core.causal a (ha.trans hk) _ _ (fun j hj => ht j (hj.trans ha.le))
  have hEmbed (u : Row (Fintype.card ↑(P.pos p k))) (z : Row (Fintype.card ↑(P.deadAt p dead k))) :
      P.embed p dead b k t₀ u z = P.embed p dead b k t u z := by
    funext j
    simp only [Program.embed,hb j.val j.isLt]
  obtain ⟨hRow,hSpan⟩ := hS.1 n (initCol E) hOld
  refine ⟨?_,?_⟩
  · intro i
    apply append_live_embed hp (G i) t
    have hEq' : Fin.init (G i) = G₀ i := congrFun hEq i
    rw [hEq',← hEmbed]
    exact hRow i
  · intro j hj hz hn
    have hj' : j < k := by
      rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h | rfl
      · exact h
      · exact (hp.ne' hz).elim
    have h := hSpan j hj' hz hn
    change GenX.xin X G₀ j = ∑ a ∈ P.keep p j (cls P.mat P.tr j), b j t₀ a • GenX.xin X G₀ a at h
    rw [he j hj'.le,hb j hj'] at h
    exact h.trans (Finset.sum_congr rfl fun a ha => by rw [he a ((mem_retained_iff.1 ha).1.trans hj').le])

/-- The event-restricted linear surrogate extends by a live block without changing old residuals. -/
lemma family_positive_restricted_reconstruction (hD : WindowRateAlgebra D) (h : WindowFacts P p .restricted K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p .restricted k} (hS : ReconstructionFor (D := D) P v p .restricted S)
    (T : FamilyPositiveWindow D P v p .restricted k) (hT : ∀ n, T.event n ⊆ S.good n) :
    ReconstructionFor (D := D) P v p .restricted (family_positive_extended_support hD h hk hp T hT) := by
  classical
  let J₀ := P.pos p k
  let J₁ := P.pos p (k+1)
  let D₀ := P.deadAt p (Set.univ : Set ℕ) k
  let D₁ := P.deadAt p (Set.univ : Set ℕ) (k+1)
  let L₁ := selectedPrefix D₁ D₀
  let L₀ := selectedPrefix D₀ D₁
  let R := selectedPrefix J₀ J₁
  let push (A : Row (Fintype.card ↑J₀) →L[ℝ] Row (Fintype.card ↑D₀)) := L₁.comp (A.comp R)
  have hL : ‖L₁‖ ≤ 1 := selectedPrefix_opNorm_le _ _
  have hR : ‖R‖ ≤ 1 := selectedPrefix_opNorm_le _ _
  have hLD : Function.LeftInverse L₁ L₀ := dead_prefix_leftInverse Set.univ hp
  have hpush : Continuous push := by
    exact continuous_const.clm_comp (continuous_id.clm_comp continuous_const)
  have hPushSur : push (P.surrogate p Set.univ k) = P.surrogate p Set.univ (k+1) := by
    apply ContinuousLinearMap.ext
    intro x
    change L₁ (P.surrogate p Set.univ k (R x)) = P.surrogate p Set.univ (k+1) x
    rw [← surrogate_prefix_commutes (dead := Set.univ) (Nat.le_succ k)]
    exact hLD _
  obtain ⟨A,hA,hd,hRec,hRate⟩ := hS
  let A₁ (n : D.Index) (E : Fin (Width (D.profile n)) → Row ((k+1)-1)) :=
    push (A n (fun i => GenX.restrRow (Nat.sub_le k 1) (E i)))
  have hmA (n : D.Index) : Measurable (A₁ n) :=
    hpush.measurable.comp ((hA n).comp (measurable_pi_iff.2 fun i =>
      (GenX.measurable_restrRow _).comp (measurable_pi_apply i)))
  refine ⟨A₁,hmA,?_,?_,?_⟩
  · intro n E c u u' hu i hi
    let a : ↑D₀ := ⟨⟨i.val.val, by
      by_contra! h
      have he : i.val.val = k := le_antisymm (Nat.le_of_lt_succ i.val.isLt) h
      have hiD : i.val ∈ D₁ := i.property
      simp only [D₁, Program.deadAt, Finset.mem_filter] at hiD
      have hz : P.pivot p i.val = 0 := hiD.2.1
      exact hp.ne' (he ▸ hz)⟩,
      by simpa [D₀,D₁,Program.deadAt] using i.property⟩
    let A₀ := A n (fun (i : Fin (Width (D.profile n))) => GenX.restrRow (Nat.sub_le k 1) (E i))
    have hR' (j : ↑J₀) (hj : P.outputClass j.val = c) :
        R u (Fintype.equivFin ↑J₀ j) = R u' (Fintype.equivFin ↑J₀ j) := by
      let j' : ↑J₁ := ⟨j.val.castSucc,by simpa [J₀,J₁,Program.pos] using j.property⟩
      rw [show R u (Fintype.equivFin ↑J₀ j) = u (Fintype.equivFin ↑J₁ j') from
          selectedPrefix_at_mem J₀ J₁ j j' rfl u,
        show R u' (Fintype.equivFin ↑J₀ j) = u' (Fintype.equivFin ↑J₁ j') from
          selectedPrefix_at_mem J₀ J₁ j j' rfl u']
      exact hu j' hj
    change L₁ (A₀ (R u)) (Fintype.equivFin ↑D₁ i) =
      L₁ (A₀ (R u')) (Fintype.equivFin ↑D₁ i)
    rw [selectedPrefix_at_mem D₁ D₀ i a rfl,selectedPrefix_at_mem D₁ D₀ i a rfl]
    exact hd n _ c _ _ hR' a hi
  · intro n E hE i
    let w := familyResampled (P := P) (v := v) D n E i
    let w₀ := familyResampled (P := P) (v := v) D n (initCol E) i
    have hRes : Fin.init w = w₀ := congrFun (family_resampled_init D n E) i
    have hGood : initCol E ∈ S.good n := hT n hE.1
    have hRec₀ := hRec n (initCol E) hGood i
    let A₀ := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (initCol E j))
    have hD₀ : pick D₀ w₀ = A₀ (pick J₀ w₀) := by
      change w₀ = P.embed p Set.univ (fun _ _ _ => 0) k 0 (pick J₀ w₀) (A₀ (pick J₀ w₀)) at hRec₀
      exact (congrArg (pick D₀) hRec₀).trans (pick_window_embed_dead _ _ _)
    have hPickL : L₀ (pick D₁ w) = pick D₀ w₀ := by
      rw [← hRes]
      exact selectedPrefix_pick (Nat.le_succ k) D₀ D₁
        (fun j hj => by simpa [D₀,D₁,Program.deadAt] using hj) w
    have hPickR : R (pick J₁ w) = pick J₀ w₀ := by
      rw [← hRes]
      exact selectedPrefix_pick (Nat.le_succ k) J₀ J₁
        (fun j hj => by simpa [J₀,J₁,Program.pos] using hj) w
    have hDead : pick D₁ w = A₁ n (fun j => GenX.restrRow (Nat.sub_le (k+1) 1) (E j)) (pick J₁ w) := by
      change pick D₁ w = L₁ (A₀ (R (pick J₁ w)))
      exact (hLD _).symm.trans (by rw [hPickL,hPickR,hD₀])
    change w = P.embed p Set.univ (fun _ _ _ => 0) (k+1) 0 (pick J₁ w)
      (A₁ n (fun j => GenX.restrRow (Nat.sub_le (k+1) 1) (E j)) (pick J₁ w))
    rw [← hDead]
    exact (embed_all_picks _ _ _).symm
  · intro ε hε
    have hOld := family_resRate_init hD (hRate ε hε)
    apply family_resRate_mono hD _ hOld
    intro n E hE
    refine ⟨family_restrict_init D n hE.1,?_⟩
    let A₀ := A n (fun j => GenX.restrRow (Nat.sub_le k 1) (initCol E j))
    have hErr : ε ≤ ‖push A₀ - P.surrogate p Set.univ (k+1)‖ := hE.2
    rw [← hPushSur] at hErr
    have hdiff : push A₀ - push (P.surrogate p Set.univ k) =
        L₁.comp ((A₀ - P.surrogate p Set.univ k).comp R) := by
      apply ContinuousLinearMap.ext
      intro x
      simp [push,ContinuousLinearMap.sub_apply,ContinuousLinearMap.comp_apply,map_sub]
    rw [hdiff] at hErr
    exact hErr.trans ((ContinuousLinearMap.opNorm_comp_le _ _).trans
      ((mul_le_mul_of_nonneg_left (ContinuousLinearMap.opNorm_comp_le _ _) (norm_nonneg _)).trans
        (by
          calc
            _ ≤ 1 * (‖A₀ - P.surrogate p Set.univ k‖ * 1) :=
              mul_le_mul hL (mul_le_mul_of_nonneg_left hR (norm_nonneg _)) (by positivity) zero_le_one
            _ = _ := by simp [A₀])))

/-- Append the new live coordinate without changing the old exact or empirical singular map. -/
lemma family_positive_window_reconstruction (hD : WindowRateAlgebra D) (h : WindowFacts P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p q k} (hS : ReconstructionFor (D := D) P v p q S)
    (T : FamilyPositiveWindow D P v p q k) (hT : ∀ n, T.event n ⊆ S.good n) :
    ReconstructionFor (D := D) P v p q (family_positive_extended_support hD h hk hp T hT) := by
  cases q with
  | restricted => exact family_positive_restricted_reconstruction hD h hk hp hS T hT
  | hybrid dead b =>
    refine ⟨family_positive_hybrid_exact_reconstruction hD h hk hp hS T hT,?_⟩
    intro c q hq ε hε
    have hR := family_resRate_init hD (hS.2 c q hq ε hε)
    apply family_resRate_mono hD _ hR
    intro n E hE
    have hEg (i : Fin (Width (D.profile n))) :
        (∑ j ∈ P.deadAt p dead k, if P.outputClass j = c then
          |familyResampled (P := P) (v := v) D n (initCol E) i j - picked (P.deadAt p dead k)
            (P.surrogate p dead k (pick (P.pos p k) (familyResampled (P := P) (v := v) D n (initCol E) i))) j|^(2*q) else 0) =
        (∑ j ∈ P.deadAt p dead (k+1), if P.outputClass j = c then
          |familyResampled (P := P) (v := v) D n E i j - picked (P.deadAt p dead (k+1))
            (P.surrogate p dead (k+1) (pick (P.pos p (k+1)) (familyResampled (P := P) (v := v) D n E i))) j|^(2*q) else 0) := by
      rw [← family_resampled_init]
      exact dead_energy_append_live hp c q (familyResampled (P := P) (v := v) D n E i)
    simpa only [Set.mem_preimage, Set.mem_setOf_eq, hEg] using hE

/-- Conditional row densities extend restricted AC, and the old reconstruction is unchanged. -/
lemma family_positive_window_support (hD : WindowRateAlgebra D) (h : WindowFacts P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupportFor (D := D) P v p q k} (hS : ReconstructionFor (D := D) P v p q S)
    (T : FamilyPositiveWindow D P v p q k) (hT : ∀ n, T.event n ⊆ S.good n) :
    ∃ S' : WindowSupportFor (D := D) P v p q (k+1), ReconstructionFor (D := D) P v p q S' :=
  ⟨family_positive_extended_support hD h hk hp T hT,family_positive_window_reconstruction hD h hk hp hS T hT⟩

/-- The fixed event is the constant family specialization. -/
lemma positive_window_support (h : Valid P p q K) (hk : k < K) (hp : 0 < P.pivot p k)
    {S : WindowSupport P v p F q k} (hS : Reconstruction P v p F q S)
    (T : PositiveWindow P v p F q k) (hT : ∀ n, T.event n ⊆ S.good n) :
    ∃ S' : WindowSupport P v p F q (k+1), Reconstruction P v p F q S' :=
  family_positive_window_support fixed_window_rate_algebra h.facts hk hp hS T hT

end TensorEngine.BorelFeedback.VarDim
