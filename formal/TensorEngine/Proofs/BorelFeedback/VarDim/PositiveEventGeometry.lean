import TensorEngine.Proofs.BorelFeedback.VarDim.FamilyGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowCutoff
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowRegression
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence

open Set Filter Finset MeasureTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)} {q : StagePolicy L}

private lemma inputClass_eq_of_orientation {a b : ℕ} (h : cls P.mat P.tr a = cls P.mat P.tr b) :
    P.inputClass a = P.inputClass b := by
  obtain ⟨hm,ht⟩ := (cls_eq_iff P.mat P.tr).1 h
  simp [Program.inputClass,hm,ht]

private lemma normalizer_eq_of_orientation {a b : ℕ} (h : cls P.mat P.tr a = cls P.mat P.tr b) :
    P.normalizer v a = P.normalizer v b := by
  have he := inputClass_eq_of_orientation (P := P) h
  obtain ⟨hm,_⟩ := (cls_eq_iff P.mat P.tr).1 h
  cases v <;> simp [Program.normalizer,hm,he]

private lemma inputClass_eq_of_opposite {a b : ℕ} (h : cls P.mat P.tr a = oppClass P.mat P.tr b) :
    P.inputClass a = P.outputClass b := by
  obtain ⟨hm,ht⟩ := (cls_eq_opp_iff P.mat P.tr).1 h
  cases ha : P.tr a <;> cases hb : P.tr b <;> simp_all [Program.inputClass,Program.outputClass]

/-- The positive-window structural event uses the active fourth moment and the two
    seed Gram blocks before taking the positive rank update. -/
lemma family_frame_window_event_of_seeds {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (hLift : ProfileRatesLift F D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) {η : ℝ} (hη : 0 < η)
    (S : WindowSupportFor (D := D) (P := P) (p := p) (v := v) q k)
    (hS : ReconstructionFor (D := D) (P := P) (p := p) (v := v) q S) (hb : FamilySeedRates P v p D q k) :
    ∃ T : FamilyFrameWindow D P v p q k η, ∀ z, T.event z ⊆ S.good z := by
  classical
  let J := P.keep p k (cls P.mat P.tr k)
  let U := P.keep p k (oppClass P.mat P.tr k)
  let X := insert k J
  let Ω := X ×ˢ X ∪ U ×ˢ U
  let g := windowSeedGate (k := k) P p
  let Γ₀ := popGram p.σ (P.freeze p) (P.pop p k).law
  let f (a b : ℕ) (t : Row k × Row L) := g a t * g b t
  let f₄ (t : Row k × Row L) := (∑ a ∈ U, g a t ^ 2)^2
  let I := P.inputClass k
  let O := P.outputClass k
  have hB := valid_jointBorel h
  have hL (j : ℕ) (hj : j < K) := valid_population_inp_memLp h hj
  have hg (a : ℕ) : Measurable (g a) := by
    unfold g windowSeedGate
    split_ifs with ha
    · exact measurable_const.mul ((hB.1.1 a (ha.trans_lt hk)).comp
        (((GenX.measurable_restrRow ha).comp measurable_fst).prodMk measurable_snd))
    · exact measurable_const
  have hX (a : ℕ) (ha : a ∈ X) : a ≤ k ∧ cls P.mat P.tr a = cls P.mat P.tr k := by
    rcases Finset.mem_insert.1 ha with rfl | h
    · exact ⟨le_rfl,rfl⟩
    · exact ⟨(mem_retained_iff.1 h).1.le,(mem_retained_iff.1 h).2.1⟩
  have hU (a : ℕ) (ha : a ∈ U) : a < k ∧ cls P.mat P.tr a = oppClass P.mat P.tr k :=
    ⟨(mem_retained_iff.1 ha).1,(mem_retained_iff.1 ha).2.1⟩
  have hCenter (a b : ℕ) : (∫ u, f a b (u,(P.pop p k).θ) ∂(P.pop p k).law) = Γ₀ a b := by
    simp only [f,g,Γ₀,popGram,windowSeedGate_population]
  obtain ⟨δ₁,hδ₁,H,hH,hTol⟩ := scaled_retained_basis_tol (mat := P.mat) (tr := P.tr) (hL k hk)
  obtain ⟨δ₂,hδ₂,hLive⟩ : ∃ δ > (0 : ℝ), ∀ Γ : ℕ → ℕ → ℝ,
      (∀ a b, (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U) → |Γ a b-Γ₀ a b| < δ) →
      0 < P.pivot p k → 0 < qF J k Γ := by
    by_cases hp : 0 < P.pivot p k
    · obtain ⟨δ,hδ,_,h⟩ := scaled_positive_seed_tol (hL k hk) hp
      exact ⟨δ,hδ,fun Γ hΓ _ => (h Γ hΓ).2.2.1⟩
    · exact ⟨1,one_pos,fun _ _ hp' => (hp hp').elim⟩
  let δ := min δ₁ δ₂
  have hδ : 0 < δ := lt_min hδ₁ hδ₂
  let δ₀ := min 1 (δ/4)
  have hδ₀ : 0 < δ₀ := lt_min one_pos (by positivity)
  obtain ⟨S₁,hS₁,rS₁,h₁⟩ := exists_family_seed_cutoff hD h hk.le hb (X ×ˢ X)
    (fun j => (I,f j.1 j.2)) (fun j hj => by
      obtain ⟨ha,hb⟩ := Finset.mem_product.1 hj
      exact ⟨(hg j.1).mul (hg j.2),Or.inl ⟨rfl,Or.inl ⟨j.1,ha,j.2,hb,rfl⟩⟩⟩)
    δ₀ hδ₀
  obtain ⟨S₂,hS₂,rS₂,h₂⟩ := exists_family_seed_cutoff hD h hk.le hb (U ×ˢ U)
    (fun j => (O,f j.1 j.2)) (fun j hj => by
      obtain ⟨ha,hb⟩ := Finset.mem_product.1 hj
      exact ⟨(hg j.1).mul (hg j.2),Or.inr ⟨rfl,Or.inl ⟨j.1,ha,j.2,hb,rfl⟩⟩⟩)
    δ₀ hδ₀
  obtain ⟨S₄,hS₄,rS₄,h₄⟩ := exists_family_seed_cutoff hD h hk.le hb ({()} : Finset Unit)
    (fun _ => (O,f₄)) (fun j _ => ⟨((Finset.measurable_sum _ fun i _ => (hg i).pow_const _).pow_const _),
      Or.inr ⟨rfl,Or.inr rfl⟩⟩) δ₀ hδ₀
  let M₀ := (∫ u, f₄ (u,(P.pop p k).θ) ∂(P.pop p k).law) + 1
  let N₀ := max 1 ⌈((2*H*√M₀)/η)^2⌉₊
  let ok (n : PosProfile C) : Prop := ∀ j ∈ Ω,
    |gramScale P v p n j.1 - 1| < min 1 (δ / (4*(1+|Γ₀ j.1 j.2|)))
  have hOk : ∀ᶠ n in F, ok n := by
    have h (j : ↑Ω) : ∀ᶠ n in F,
        |gramScale P v p n j.val.1 - 1| < min 1 (δ / (4*(1+|Γ₀ j.val.1 j.val.2|))) := by
      have hj : j.val.1 < K := by
        rcases Finset.mem_union.1 j.property with hm|hm
        · exact (hX _ (Finset.mem_product.1 hm).1).1.trans_lt hk
        · exact (hU _ (Finset.mem_product.1 hm).1).1.trans hk
      have hpos : 0 < min 1 (δ / (4*(1+|Γ₀ j.val.1 j.val.2|))) := lt_min one_pos (by positivity)
      exact ((hl.gram j.val.1 hj).eventually (Metric.ball_mem_nhds 1 hpos)).mono fun n hn => by
        simpa only [Metric.mem_ball,Real.dist_eq] using hn
    filter_upwards [Filter.eventually_all.2 h] with n hn j hj
    exact hn ⟨j,hj⟩
  let G (z : D.Index) :=
    S.good z ∩ (S₁ z ∩ (S₂ z ∩ (S₄ z ∩ {E | N₀ ≤ minDim (D.profile z).1 ∧ ok (D.profile z)})))
  have hG (z : D.Index) : MeasurableSet (G z) :=
    (S.measurable z).inter ((hS₁ z).1.inter ((hS₂ z).1.inter ((hS₄ z).1.inter
      (MeasurableSet.const _))))
  have hSmall : familyResRate D (fun z => {E : Fin (Width (D.profile z)) → Row k |
      minDim (D.profile z).1 < N₀}) :=
    hLift (fun n => Limits.weightLaw (Width n) k {E | minDim n.1 < N₀}) (resRate_small_min N₀)
  have hFail : familyResRate D (fun z => {E : Fin (Width (D.profile z)) → Row k | ¬ok (D.profile z)}) := by
    apply hD.mono _ (hLift _ (eventual_profile_exception {n | ok n} hOk))
    intro z
    by_cases hz : ok (D.profile z)
    · simp [hz]
    · simp only [Set.mem_setOf_eq,if_neg hz]
      exact prob_le_one
  have hRare : familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k \ G z) := by
    apply family_resRate_mono hD _ (family_resRate_union hD S.rare (family_resRate_union hD rS₁
      (family_resRate_union hD rS₂ (family_resRate_union hD rS₄ (family_resRate_union hD hSmall hFail)))))
    rintro z E ⟨hR,hE⟩
    by_contra H'
    apply hE
    refine ⟨?_,?_,?_,?_,?_,?_⟩
    · by_contra hn
      exact H' (Or.inl ⟨hR,hn⟩)
    · by_contra hn
      exact H' (Or.inr (Or.inl ⟨hR,hn⟩))
    · by_contra hn
      exact H' (Or.inr (Or.inr (Or.inl ⟨hR,hn⟩)))
    · by_contra hn
      exact H' (Or.inr (Or.inr (Or.inr (Or.inl ⟨hR,hn⟩))))
    · exact le_of_not_gt fun hn => H' (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl hn)))))
    · by_contra hn
      exact H' (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr hn)))))
  have hStruct (z : D.Index) (E : Fin (Width (D.profile z)) → Row k) (he : E ∈ G z) :
      (let n := D.profile z
       let x := GenX.xin (P.paddedWith v n (D.seed z)) (familyResampled (P := P) (v := v) D z E)
       WindowFrame P p k x ∧ (∀ i, projU x U i i ≤ η) ∧
          (0 < P.pivot p k → gsNrm (cls P.mat P.tr) x k ≠ 0)) := by
    let n := D.profile z
    let Xmap : GenX.InMap := P.paddedWith v n (D.seed z)
    let A := familyResampled (P := P) (v := v) D z E
    let t := P.scalarsWith n (D.seed z) A
    let x := GenX.xin Xmap A
    let Γ a b := ip (x a) (x b)
    let γ (c : C) (a b : ℕ) := winAvg (n.1 c) (fun i => f a b (A i,t))
    have hγ₁ (a b : ℕ) (ha : a ∈ X) (hb : b ∈ X) : |γ I a b - Γ₀ a b| < δ₀ := by
      rw [← hCenter a b]
      exact h₁ z E he.2.1 (a,b) (Finset.mem_product.2 ⟨ha,hb⟩)
    have hγ₂ (a b : ℕ) (ha : a ∈ U) (hb : b ∈ U) : |γ O a b - Γ₀ a b| < δ₀ := by
      rw [← hCenter a b]
      exact h₂ z E he.2.2.1 (a,b) (Finset.mem_product.2 ⟨ha,hb⟩)
    have hAct (a b : ℕ) (hab : (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U)) : |Γ a b - Γ₀ a b| < δ := by
      have hmem : (a,b) ∈ Ω := Finset.mem_union.2 (hab.imp Finset.mem_product.2 Finset.mem_product.2)
      have ha : a ≤ k := hab.elim (fun x => (hX a x.1).1) (fun x => (hU a x.1).1.le)
      have hb : b ≤ k := hab.elim (fun x => (hX b x.2).1) (fun x => (hU b x.2).1.le)
      have hcl : cls P.mat P.tr a = cls P.mat P.tr b := hab.elim
        (fun x => (hX a x.1).2.trans (hX b x.2).2.symm)
        (fun x => (hU a x.1).2.trans (hU b x.2).2.symm)
      have hσ := hl.sameScale a (ha.trans_lt hk) b (hb.trans_lt hk) hcl
      have hs : |γ (P.inputClass a) a b - Γ₀ a b| < δ₀ := by
        rcases hab with ⟨ha,hb⟩ | ⟨ha,hb⟩
        · rw [inputClass_eq_of_orientation (hX a ha).2]
          exact hγ₁ a b ha hb
        · rw [inputClass_eq_of_opposite (hU a ha).2]
          exact hγ₂ a b ha hb
      let α := gramScale P v p n a
      have hα := he.2.2.2.2.2 (a,b) hmem
      have ha₀ : |α| ≤ 2 := by
        have hh : |α-1| ≤ 1 := hα.le.trans (min_le_left _ _)
        have htri := abs_sub_le α 1 0
        rw [sub_zero,sub_zero,abs_one] at htri
        linarith
      have ha₁ : |α-1| * |Γ₀ a b| ≤ δ/4 := by
        refine (mul_le_mul_of_nonneg_right (hα.le.trans (min_le_right _ _)) (abs_nonneg _)).trans ?_
        calc
          _ ≤ (δ/(4*(1+|Γ₀ a b|)))*(1+|Γ₀ a b|) :=
            mul_le_mul_of_nonneg_left (by linarith) (by positivity)
          _ = _ := by field_simp
      change |GenX.empGram Xmap A a b - Γ₀ a b| < δ
      rw [padded_same_gram_scaled n (D.seed z) p A ha hb hcl (hl.positive a (ha.trans_lt hk)).ne' hσ]
      change |α*γ (P.inputClass a) a b - Γ₀ a b| < δ
      rw [show α*γ (P.inputClass a) a b - Γ₀ a b =
        α*(γ (P.inputClass a) a b - Γ₀ a b) + (α-1)*Γ₀ a b by ring]
      refine (abs_add_le _ _).trans_lt ?_
      simp only [abs_mul]
      have hm : |α| * |γ (P.inputClass a) a b - Γ₀ a b| ≤ 2*(δ/4) :=
        mul_le_mul ha₀ (hs.le.trans (min_le_right _ _)) (abs_nonneg _) (by norm_num)
      linarith
    obtain ⟨hC,hD,_⟩ := hTol Γ (fun a b hab => (hAct a b hab).trans_le (min_le_left _ _))
    have hLev (i : Fin (Width n)) : projU x U i i ≤ η := by
      by_cases hu : U.Nonempty
      · obtain ⟨j₀,hj₀⟩ := hu
        let r := n.1 O
        let hn := le_outerWidth n.1 O
        let y (j : ℕ) (i : Fin r) := g j (A (Fin.castLE hn i),t)
        let α := √((Width n : ℝ)/n.1 (P.normalizer v j₀)) / p.σ j₀
        have hα : α ≠ 0 := by
          refine div_ne_zero (Real.sqrt_pos.2 (div_pos ?_ (Nat.cast_pos.2 (n.2 _)))).ne'
            (hl.positive j₀ ((hU _ hj₀).1.trans hk)).ne'
          exact Nat.cast_pos.2 ((n.2 O).trans_le hn)
        have hPad (j : ℕ) (hj : j ∈ U) (i : Fin (Width n)) :
            x j i = if hi : i.val < r then α*y j ⟨i.val,hi⟩ else 0 := by
          have hcl := (hU j hj).2.trans (hU j₀ hj₀).2.symm
          have hσ := hl.sameScale j ((hU _ hj).1.trans hk) j₀ ((hU _ hj₀).1.trans hk) hcl
          change GenX.xin Xmap A j i = _
          rw [window_xin_eq n (D.seed z) A (hU _ hj).1.le i,inputClass_eq_of_opposite (hU _ hj).2,
            normalizer_eq_of_orientation (v := v) hcl]
          split_ifs with hi
          · simp only [y,g,windowSeedGate,dite_eq_left (hU _ hj).1.le,t,α,hσ]
            field_simp [(hl.positive j₀ ((hU _ hj₀).1.trans hk)).ne']
            rfl
          · rfl
        let B (a b : ℕ) := if a ∈ U ∧ b ∈ U then ip (y a) (y b) else Γ₀ a b
        have hCrop (a b : ℕ) : ip (y a) (y b) = γ O a b := by
          rw [show γ O a b = winAvg r (fun i => f a b (A i,t)) from rfl,winAvg_eq hn]
          simp only [ip,div_eq_mul_inv,y,f]
          ring
        have hClose (a b : ℕ) (hab : (a ∈ X ∧ b ∈ X) ∨ (a ∈ U ∧ b ∈ U)) :
            |B a b - Γ₀ a b| < δ := by
          by_cases h : a ∈ U ∧ b ∈ U
          · rw [show B a b = ip (y a) (y b) from if_pos h,hCrop]
            exact (hγ₂ a b h.1 h.2).trans_le ((min_le_right _ _).trans (by linarith))
          · simp [B,h,hδ]
        obtain ⟨_,hDu,hI⟩ := hTol B (fun a b hab => (hClose a b hab).trans_le (min_le_left _ _))
        have hG : gramMat (fun a b => ip (y a) (y b)) U = gramMat B U :=
          Matrix.ext fun a b => (if_pos ⟨a.property,b.property⟩).symm
        have hDu' : IsUnit (gramMat (fun a b => ip (y a) (y b)) U).det := hG.symm ▸ hDu
        have hI' : invNormF U (fun a b => ip (y a) (y b)) ≤ 2*H := by
          rw [invNormF,hG]
          exact hI
        have h4' := h₄ z E he.2.2.2.1 () (Finset.mem_singleton_self _)
        have hM : (r : ℝ)⁻¹ * ∑ i, (∑ j ∈ U, y j i ^ 2)^2 ≤ M₀ := by
          have hh : winAvg r (fun i => f₄ (A i,t)) ≤ M₀ := by
            dsimp only [M₀]
            have hl := h4'.trans_le (min_le_left _ _)
            linarith [le_abs_self (winAvg r (fun i => f₄ (A i,t)) -
              ∫ u, f₄ (u,(P.pop p k).θ) ∂(P.pop p k).law)]
          rw [winAvg_eq hn] at hh
          exact hh
        exact leverage_from_scaled_window (n.2 O) hn x y U hα hPad hDu' hI' hM hη
          (he.2.2.2.2.1.trans (minDim_le n.1 O)) i
      · letI : IsEmpty (↑U) := ⟨fun i => hu ⟨i.val,i.property⟩⟩
        rw [projU,Matrix.mul_apply,Fintype.sum_empty]
        exact hη.le
    obtain ⟨hXSpan,hUSpan⟩ := family_earlier_spans (D := D) h hk hL hS he.1
    have hJ (j : ℕ) (hj : j ∈ J) : j < k ∧ cls P.mat P.tr j = cls P.mat P.tr k :=
      ⟨(mem_retained_iff.1 hj).1,(mem_retained_iff.1 hj).2.1⟩
    have hs := gsNrm_sq_eq_qF (cls P.mat P.tr) x hJ hXSpan hC
    refine ⟨⟨hXSpan,hUSpan,hC,hD⟩,hLev,?_⟩
    intro hp hzero
    have hq := hLive Γ (fun a b hab => (hAct a b hab).trans_le (min_le_right _ _)) hp
    rw [hzero,zero_pow two_ne_zero] at hs
    exact hq.ne' hs.symm
  exact ⟨⟨G,hG,fun n E hE => S.subset n hE.1,hRare,fun n E hn => (hStruct n E hn).1,
      fun n E hn => (hStruct n E hn).2.1,fun n E hn => (hStruct n E hn).2.2⟩,
    fun _ _ h => h.1⟩

/-- Positive conditional densities use the common frame event and require nonzero innovation. -/
lemma family_positive_window_event_of_seeds {D : WindowFamily C L} (hD : WindowRateAlgebra D)
    (hLift : ProfileRatesLift F D) (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k)
    (S : WindowSupportFor (D := D) (P := P) (v := v) (p := p) q k)
    (hS : ReconstructionFor (D := D) (P := P) (v := v) (p := p) q S) (hb : FamilySeedRates P v p D q k) :
    ∃ T : FamilyPositiveWindow D P v p q k, ∀ z, T.event z ⊆ S.good z := by
  obtain ⟨T,hT⟩ := family_frame_window_event_of_seeds hD hLift h hl hk (by norm_num : (0 : ℝ) < 1/2) S hS hb
  refine ⟨⟨T.event,T.measurable,T.subset,T.rare,?_,T.leverage⟩,hT⟩
  intro z E hE
  obtain ⟨hX,hU,hC,hD⟩ := T.frame z E hE
  exact ⟨hX,hU,hC,hD,T.live z E hE hp,fun i => (T.leverage z E hE i).trans_lt (by norm_num)⟩

lemma positive_window_event_of_seeds (h : Valid P p q K) (hl : ActiveLimits P v p F K)
    (hk : k < K) (hp : 0 < P.pivot p k) (S : WindowSupport P v p F q k)
    (hS : Reconstruction P v p F q S) (hb : SeedRates P v p F q k) :
    ∃ T : FamilyPositiveWindow (WindowFamily.fixed (L := L) F) P v p q k, ∀ n, T.event n ⊆ S.good n :=
  family_positive_window_event_of_seeds fixed_window_rate_algebra fixed_lifts_profile_rates h hl hk hp S hS hb

end TensorEngine.BorelFeedback.VarDim
