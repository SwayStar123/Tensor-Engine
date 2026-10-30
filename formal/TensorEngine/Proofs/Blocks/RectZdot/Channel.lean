/- Rectangular-class Ż: the channel-copy lemma. The pairs (s; a, b), s in k's class, form a copy of the channel-b
   Gram-Schmidt recursion of the block inputs scaled by 1/√(dI w): their embedded Cholesky factor is that of channel b
   (`cholRec_transport`, a general reindexing of `cholRec`), their Gram is `bGram / dI`, and so their limit directions
   and residual are `bDir` and `bRes / √(dI w)`. The pairs (t; b, a) of an opposite use t are the channel-a copy of
   t's class. -/
import TensorEngine.Proofs.Blocks.RectZdot.Index
import TensorEngine.Proofs.Programs.General.X.MCalc

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

/-! ### Reindexing a Cholesky recursion -/

section Transport

variable {M M' : ℕ}

/-- The class-filtered sum over `Fin (ι n)` is the filtered sum over `Fin n` along the class-preserving embedding ι
    that hits every class member below ι n. -/
lemma sum_reindex (c : ℕ → Fin M) (c' : ℕ → Fin M') (ι : ℕ → ℕ) (hmono : StrictMono ι)
    (hcls : ∀ s k, c (ι s) = c (ι k) ↔ c' s = c' k)
    (hsurj : ∀ k e, e < ι k → c e = c (ι k) → ∃ s, ι s = e) (n : ℕ) (F : ℕ → ℝ) :
    (∑ t : Fin (ι n), if c t = c (ι n) then F t else 0)
      = ∑ t : Fin n, if c' t = c' n then F (ι t) else 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun t => if c t = c (ι n) then F t else 0) (ι n),
    Fin.sum_univ_eq_sum_range (fun t => if c' t = c' n then F (ι t) else 0) n]
  have hpt : ∀ t, (if c' t = c' n then F (ι t) else 0) = if c (ι t) = c (ι n) then F (ι t) else 0 := by
    intro t
    simp only [hcls]
  symm
  refine Finset.sum_bij_ne_zero (fun t _ _ => ι t) (fun t ht _ => ?_) (fun t _ _ t' _ _ h => hmono.injective h)
    (fun e he hne => ?_) (fun t _ _ => hpt t)
  · exact Finset.mem_range.2 (hmono (Finset.mem_range.1 ht))
  · have hc : c e = c (ι n) := by
      by_contra h
      exact hne (if_neg h)
    obtain ⟨s, rfl⟩ := hsurj n e (Finset.mem_range.1 he) hc
    refine ⟨s, Finset.mem_range.2 (hmono.lt_iff_lt.1 (Finset.mem_range.1 he)), ?_, rfl⟩
    rw [hpt]
    exact hne

/-- **Transporting a Cholesky recursion.** If ι embeds the instructions of one class (of the primed recursion) into
    the instructions of the unprimed one, preserving classes, hitting every class member below its image, and the
    Gram matrices of that class (below N) differ by the factor lam², then the Cholesky factors differ by lam. -/
theorem cholRec_transport (c : ℕ → Fin M) (c' : ℕ → Fin M') (Γ Γ' : ℕ → ℕ → ℝ) (ι : ℕ → ℕ) (lam : ℝ)
    (hlam : 0 < lam) (hmono : StrictMono ι) (hcls : ∀ s k, c (ι s) = c (ι k) ↔ c' s = c' k)
    (hsurj : ∀ k e, e < ι k → c e = c (ι k) → ∃ s, ι s = e) (N : ℕ) (κ : Fin M')
    (hΓ : ∀ s u, s < N → u < N → c' s = κ → c' u = κ → Γ (ι s) (ι u) = lam ^ 2 * Γ' s u) :
    ∀ k s, k < N → c' k = κ → cholRec c Γ (ι k) (ι s) = lam * cholRec c' Γ' k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  intro hkN hκ
  rcases lt_trichotomy s k with hsk | rfl | hks
  · by_cases hc : c' s = c' k
    · have hcc : c (ι s) = c (ι k) := (hcls s k).2 hc
      have hsκ : c' s = κ := hc.trans hκ
      rw [cholRec_lt_same c Γ (hmono hsk) hcc, cholRec_lt_same c' Γ' hsk hc, ← hcc,
        sum_reindex c c' ι hmono hcls hsurj s (fun t => cholRec c Γ (ι s) t * cholRec c Γ (ι k) t),
        hΓ k s hkN (hsk.trans hkN) hκ hsκ, ihk s hsk s (hsk.trans hkN) hsκ]
      have hsum : (∑ t : Fin s, if c' t = c' s then cholRec c Γ (ι s) (ι t) * cholRec c Γ (ι k) (ι t) else 0)
          = lam ^ 2 * ∑ t : Fin s, if c' t = c' k then cholRec c' Γ' s t * cholRec c' Γ' k t else 0 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        rw [← hc]
        by_cases ht : c' t = c' s
        · rw [if_pos ht, if_pos ht, ihk s hsk t (hsk.trans hkN) hsκ, ihs t t.isLt hkN hκ]
          ring
        · rw [if_neg ht, if_neg ht, mul_zero]
      rw [hsum]
      by_cases h0 : cholRec c' Γ' s s = 0
      · simp [h0]
      · field_simp
    · rw [cholRec_eq_zero_of_ne c Γ (k := ι k) (s := ι s) (fun h => hc ((hcls s k).1 h)),
        cholRec_eq_zero_of_ne c' Γ' (k := k) (s := s) hc, mul_zero]
  · rw [cholRec_diag, cholRec_diag,
      sum_reindex c c' ι hmono hcls hsurj s (fun t => cholRec c Γ (ι s) t ^ 2), hΓ s s hkN hkN hκ hκ]
    have hsum : (∑ t : Fin s, if c' t = c' s then cholRec c Γ (ι s) (ι t) ^ 2 else 0)
        = lam ^ 2 * ∑ t : Fin s, if c' t = c' s then cholRec c' Γ' s t ^ 2 else 0 := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      by_cases ht : c' t = c' s
      · rw [if_pos ht, if_pos ht, ihs t t.isLt hkN hκ]
        ring
      · rw [if_neg ht, if_neg ht, mul_zero]
    rw [hsum, ← mul_sub, Real.sqrt_mul (sq_nonneg lam), Real.sqrt_sq hlam.le]
  · rw [cholRec_gt c Γ (hmono hks), cholRec_gt c' Γ' hks, mul_zero]

end Transport

/-! ### The pairs of a class at fixed channels -/

variable {D : ℕ} (S : Spec D)

lemma Spec.outD_eq_of_cls {s u : ℕ} (h : cls S.mat S.tr s = cls S.mat S.tr u) :
    S.outD s = S.outD u ∧ S.inD s = S.inD u := by
  obtain ⟨hm, ht⟩ := (cls_eq_iff S.mat S.tr).1 h
  unfold Spec.outD Spec.inD
  rw [hm, ht]
  exact ⟨rfl, rfl⟩

lemma Spec.dI_pos {s : ℕ} {a b : Fin D} (ha : (a : ℕ) < S.outD s) (hb : (b : ℕ) < S.inD s) :
    0 < S.dI (S.mat s) := by
  unfold Spec.outD at ha
  unfold Spec.inD at hb
  split_ifs at ha hb <;> omega

/-- The block sizes of an opposite use are swapped. -/
lemma Spec.dims_of_opp {t k : ℕ} (h : OppUse S t k) : S.outD t = S.inD k ∧ S.inD t = S.outD k := by
  obtain ⟨hm, ht⟩ := (cls_eq_opp_iff S.mat S.tr).1 h
  unfold Spec.outD Spec.inD
  rw [hm]
  cases htk : S.tr k <;> cases htt : S.tr t <;> simp_all

lemma strictMono_eIdx (a b : Fin D) : StrictMono fun u => eIdx (D := D) u a b :=
  fun _ _ h => eIdx_lt_eIdx_of_lt h a b a b

/-- The pairs (s; a, b) and (u; a, b) share a class iff s and u do (needs distinct labels). -/
lemma cls_eIdx_eq_iff (hlab : LabInj S) (a b : Fin D) (s u : ℕ) :
    cls (eMat S) (eTr S) (eIdx s a b) = cls (eMat S) (eTr S) (eIdx u a b) ↔
      cls S.mat S.tr s = cls S.mat S.tr u := by
  rw [cls_eq_iff, cls_eq_iff, eMat_eIdx, eMat_eIdx, eTr_eIdx, eTr_eIdx]
  constructor
  · rintro ⟨h1, h2⟩
    exact ⟨(hlab _ _ _ _ _ _ h1).1, h2⟩
  · rintro ⟨hw, htr⟩
    rw [hw, htr]
    exact ⟨rfl, rfl⟩

/-- A pair in the class of (u; a, b) is (s; a, b) for some use s (needs distinct labels). -/
lemma exists_of_cls_eIdx (hlab : LabInj S) (a b : Fin D) (u e : ℕ)
    (h : cls (eMat S) (eTr S) e = cls (eMat S) (eTr S) (eIdx u a b)) : ∃ s, e = eIdx s a b := by
  obtain ⟨s, a', b', rfl⟩ := exists_eIdx S.hD e
  rw [cls_eq_iff] at h
  simp only [eMat_eIdx, eTr_eIdx] at h
  obtain ⟨h1, h2⟩ := h
  obtain ⟨-, ha, hb⟩ := hlab _ _ _ _ _ _ h1
  rw [h2] at ha hb
  refine ⟨s, ?_⟩
  cases htr : S.tr u <;> simp only [htr, Bool.false_eq_true, if_false, if_true] at ha hb <;> rw [ha, hb]

lemma eMat_eq_of_cls (hlab : LabInj S) (a b : Fin D) {s u : ℕ} (h : cls S.mat S.tr s = cls S.mat S.tr u) :
    eMat S (eIdx s a b) = eMat S (eIdx u a b) :=
  ((cls_eq_iff _ _).1 ((cls_eIdx_eq_iff S hlab a b s u).2 h)).1

/-- The class sum of the pair (n; a, b) is the class sum over the uses of n's class. -/
lemma sum_pair (hlab : LabInj S) (a b : Fin D) (n : ℕ) (F : ℕ → ℝ) :
    (∑ t : Fin (eIdx n a b), if cls (eMat S) (eTr S) t = cls (eMat S) (eTr S) (eIdx n a b) then F t else 0)
      = ∑ t : Fin n, if cls S.mat S.tr t = cls S.mat S.tr n then F (eIdx t a b) else 0 :=
  sum_reindex _ _ _ (strictMono_eIdx a b) (cls_eIdx_eq_iff S hlab a b)
    (fun u e _ he => (exists_of_cls_eIdx S hlab a b u e he).imp fun _ h => h.symm) n F

/-- The embedded input at the pair (s; a, b) at the horizon, for channels inside the block sizes of s. -/
lemma inpM_eIdx' {K s : ℕ} (hs : s < K) (a b : Fin D) (ha : (a : ℕ) < S.outD s) (hb : (b : ℕ) < S.inD s)
    (ξ : Fin (K * (D * D)) → ℝ) :
    inpM (eσ S) (eφ S) (rθ S K) (K * (D * D)) (eIdx s a b)
        (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
      = bInp S K s b ξ / Real.sqrt (S.dI (S.mat s)) :=
  inpM_eIdx S hs ⟨a, ha⟩ ⟨b, hb⟩ ξ

/-- **The Gram at a pair class.** The embedded Gram of the pairs (s; a, b), (u; a, b) of one class is the channel-b
    Gram of the block inputs over dI w. -/
lemma gram_pair {K s u : ℕ} (hs : s < K) (hu : u < K) (hsu : cls S.mat S.tr s = cls S.mat S.tr u) (a b : Fin D)
    (ha : (a : ℕ) < S.outD s) (hb : (b : ℕ) < S.inD s) :
    GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx s a b) (eIdx u a b)
      = bGram S K b s u / S.dI (S.mat s) := by
  obtain ⟨hmat, -⟩ := (cls_eq_iff S.mat S.tr).1 hsu
  obtain ⟨hout, hin⟩ := S.outD_eq_of_cls hsu
  unfold GenX.gramG bGram
  rw [← integral_div]
  congr 1
  funext ξ
  rw [inpM_eIdx' S hs a b ha hb, inpM_eIdx' S hu a b (hout ▸ ha) (hin ▸ hb), ← hmat, div_mul_div_comm,
    Real.mul_self_sqrt (Nat.cast_nonneg _)]

/-- **The Cholesky factor at a pair class.** The embedded factor of the pairs (k; a, b), (s; a, b) of the class of s0
    is the channel-b factor of the block inputs over √(dI w). -/
lemma chol_pair (hlab : LabInj S) {K s0 : ℕ} (a b : Fin D) (ha : (a : ℕ) < S.outD s0) (hb : (b : ℕ) < S.inD s0) :
    ∀ k s, k < K → cls S.mat S.tr k = cls S.mat S.tr s0 →
      cholRec (cls (eMat S) (eTr S)) (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K))
          (eIdx k a b) (eIdx s a b)
        = (Real.sqrt (S.dI (S.mat s0)))⁻¹ * bChol S K b k s := by
  have hd : (0 : ℝ) < S.dI (S.mat s0) := by exact_mod_cast S.dI_pos ha hb
  refine cholRec_transport (cls (eMat S) (eTr S)) (cls S.mat S.tr) _ (bGram S K b) (fun u => eIdx u a b) _
    (inv_pos.2 (Real.sqrt_pos.2 hd)) (strictMono_eIdx a b) (cls_eIdx_eq_iff S hlab a b)
    (fun k e _ he => (exists_of_cls_eIdx S hlab a b k e he).imp fun _ h => h.symm) K (cls S.mat S.tr s0) ?_
  intro s u hsK huK hs hu
  have hsu : cls S.mat S.tr s = cls S.mat S.tr u := hs.trans hu.symm
  rw [gram_pair S hsK huK hsu a b ((S.outD_eq_of_cls hs).1 ▸ ha) ((S.outD_eq_of_cls hs).2 ▸ hb),
    ((cls_eq_iff S.mat S.tr).1 hs).1, inv_pow, Real.sq_sqrt hd.le, div_eq_inv_mul]

/-! ### The limit directions at a pair class -/

/-- The embedded direction at the pair (s; a, b) is the channel-b direction of the block inputs, as soon as the
    instruction (s; a, b) is used again (its matrix label recurs later). -/
lemma dir_eIdx_gen (hPL : BlockPL S) (hlab : LabInj S) {K : ℕ} (ξ : Fin (K * (D * D)) → ℝ) :
    ∀ (s : ℕ) (a b : Fin D), (a : ℕ) < S.outD s → (b : ℕ) < S.inD s →
      usedLater (eMat S) (K * (D * D)) (eIdx s a b) →
      sg (rSt S K ξ) 1 (eIdx s a b) = bDir S K b ξ s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro a b ha hb hlat
  have hφ := jointPL_eφ S hPL
  obtain ⟨u, hu, hmu⟩ := hlat
  obtain ⟨hlt, huK⟩ := Finset.mem_Ioo.1 hu
  have hsK : s < K := Nat.lt_of_mul_lt_mul_right ((le_eIdx s a b).trans_lt (hlt.trans huK))
  have hd : (0 : ℝ) < S.dI (S.mat s) := by exact_mod_cast S.dI_pos ha hb
  have hlam : 0 < (Real.sqrt (S.dI (S.mat s)))⁻¹ := inv_pos.2 (Real.sqrt_pos.2 hd)
  have hchol := chol_pair S hlab (K := K) a b ha hb
  rw [sg_dir_rec (eMat S) (eTr S) (eσ S) (eφ S) (hlt.trans huK) (rθ S K) ξ]
  have h3 : GenX.pg (rθ S K) 3 (eIdx s a b) (eIdx s a b)
      = ((Real.sqrt (S.dI (S.mat s)))⁻¹ * bChol S K b s s)⁻¹ := by
    rw [pg_star_lam (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) hφ (hlt.trans huK), if_pos ⟨u, hu, hmu⟩,
      pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) hφ (hlt.trans huK) le_rfl, hchol s s hsK rfl]
  have hsum : (∑ t : Fin (eIdx s a b), if cls (eMat S) (eTr S) t = cls (eMat S) (eTr S) (eIdx s a b) then
        GenX.pg (rθ S K) 0 (eIdx s a b) t * sg (rSt S K ξ) 1 t else 0)
      = (Real.sqrt (S.dI (S.mat s)))⁻¹
        * ∑ t : Fin s, if cls S.mat S.tr t = cls S.mat S.tr s then bChol S K b s t * bDir S K b ξ t else 0 := by
    rw [sum_pair S hlab a b s (fun t => GenX.pg (rθ S K) 0 (eIdx s a b) t * sg (rSt S K ξ) 1 t), Finset.mul_sum]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cls S.mat S.tr t = cls S.mat S.tr s
    · have hts : eIdx t a b < eIdx s a b := strictMono_eIdx a b t.isLt
      rw [if_pos ht, if_pos ht,
        pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) hφ (hlt.trans huK) hts.le, hchol s t hsK rfl,
        ih t t.isLt a b ((S.outD_eq_of_cls ht).1 ▸ ha) ((S.outD_eq_of_cls ht).2 ▸ hb)
          ⟨u, Finset.mem_Ioo.2 ⟨hts.trans hlt, huK⟩, hmu.trans (eMat_eq_of_cls S hlab a b ht.symm)⟩]
      ring
    · rw [if_neg ht, if_neg ht, mul_zero]
  rw [h3, hsum, inpM_eIdx' S hsK a b ha hb, bDir, div_eq_inv_mul, mul_inv, ← mul_sub]
  have hl : ((Real.sqrt (S.dI (S.mat s)))⁻¹)⁻¹ * (Real.sqrt (S.dI (S.mat s)))⁻¹ = 1 := inv_mul_cancel₀ hlam.ne'
  calc _ = ((Real.sqrt (S.dI (S.mat s)))⁻¹)⁻¹ * (Real.sqrt (S.dI (S.mat s)))⁻¹ * (bChol S K b s s)⁻¹ *
        (bInp S K s b ξ - ∑ t : Fin s, if cls S.mat S.tr t = cls S.mat S.tr s then
          bChol S K b s t * bDir S K b ξ t else 0) := by ring
    _ = _ := by rw [hl, one_mul]

/-- **The pair direction is the channel direction.** The embedded direction of (s; a, b) is the channel-b direction of
    the block inputs, whenever s's class is used again below K. -/
lemma dir_eIdx (hPL : BlockPL S) (hlab : LabInj S) {K s : ℕ} (a : Fin (S.outD s)) (b : Fin (S.inD s))
    (hlater : ∃ k, s < k ∧ k < K ∧ cls S.mat S.tr k = cls S.mat S.tr s) (ξ : Fin (K * (D * D)) → ℝ) :
    sg (rSt S K ξ) 1 (eIdx s (S.chO s a) (S.chI s b)) = bDir S K (S.chI s b) ξ s := by
  obtain ⟨k, hsk, hkK, hk⟩ := hlater
  exact dir_eIdx_gen S hPL hlab ξ s _ _ a.isLt b.isLt ⟨eIdx k (S.chO s a) (S.chI s b),
    Finset.mem_Ioo.2 ⟨eIdx_lt_eIdx_of_lt hsk _ _ _ _, eIdx_lt hkK _ _⟩, eMat_eq_of_cls S hlab _ _ hk⟩

/-- **The opposite pair direction.** For an earlier opposite use t of k, the embedded direction of the pair
    (t; b, a) is the channel-a direction of the block inputs of t's class (the later use is k itself). -/
lemma dir_eIdx_opp (hPL : BlockPL S) (hlab : LabInj S) {K k t : ℕ} (hk : k < K) (htk : t < k) (ht : OppUse S t k)
    (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    sg (rSt S K ξ) 1 (eIdx t (S.chI k b) (S.chO k a)) = bDir S K (S.chO k a) ξ t := by
  obtain ⟨hout, hin⟩ := S.dims_of_opp ht
  refine dir_eIdx_gen S hPL hlab ξ t _ _ (hout ▸ b.isLt) (hin ▸ a.isLt) ⟨eIdx k (S.chO k a) (S.chI k b),
    Finset.mem_Ioo.2 ⟨eIdx_lt_eIdx_of_lt htk _ _ _ _, eIdx_lt hk _ _⟩, ?_⟩
  obtain ⟨-, htr⟩ := (cls_eq_opp_iff S.mat S.tr).1 ht
  rw [eMat_eIdx, eMat_eIdx, ((cls_eq_opp_iff S.mat S.tr).1 ht).1]
  cases htk' : S.tr k <;> cases htt : S.tr t <;> simp_all

/-! ### The residual of a pair -/

lemma inpM_stage {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K e : ℕ} (h : e ≤ K) (ξ : Fin K → ℝ) :
    inpM σ φ (thetaStarG mat tr σ φ ψ K e) e e
        (zG mat tr σ φ e (thetaStarG mat tr σ φ ψ K e) (fun i => ξ (Fin.castLE h i)))
      = inpM σ φ (thetaStarG mat tr σ φ ψ K K) K e (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) := by
  unfold inpM
  rw [dif_pos le_rfl, dif_pos h]
  congr 2
  · funext b
    exact (pg_thetaStarGM_stage mat tr σ φ ψ h 4 b.isLt b.isLt).symm
  · funext c
    exact (zG_stage mat tr σ φ ψ h ξ c).symm

lemma res_eIdx_gen (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a b : Fin D)
    (ha : (a : ℕ) < S.outD k) (hb : (b : ℕ) < S.inD k) (ξ : Fin (K * (D * D)) → ℝ) :
    resStar (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (eIdx k a b)
        (fun i => ξ (Fin.castLE (eIdx_lt hk a b).le i))
      = bRes S K k b ξ / Real.sqrt (S.dI (S.mat k)) := by
  have hφ := jointPL_eφ S hPL
  have hle := (eIdx_lt hk a b).le
  have hchol := chol_pair S hlab (K := K) a b ha hb
  unfold resStar
  rw [inpM_stage (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) hle ξ, inpM_eIdx' S hk a b ha hb]
  have hstage : ∀ u : Fin (eIdx k a b),
      cholRec (cls (eMat S) (eTr S)) (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (eIdx k a b)
          (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (eIdx k a b))) (eIdx k a b) u
        * sg (GenX.stG (eMat S) (eTr S) (eσ S) (eφ S) (eIdx k a b)
          (thetaStarG (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (eIdx k a b))
          (fun i => ξ (Fin.castLE hle i))) 1 u
      = cholRec (cls (eMat S) (eTr S)) (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K))
          (eIdx k a b) u * sg (rSt S K ξ) 1 u := by
    intro u
    rw [cholRec_congr (cls (eMat S) (eTr S)) (eIdx k a b)
      (fun c d hc hd => (gramGM_stage (eMat S) (eTr S) (eσ S) hφ hle hc hd).symm) u, sg, dif_pos u.isLt, sg,
      dif_pos (u.isLt.trans_le hle)]
    congr 1
    exact (stG_stage (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) hle ξ ⟨u, u.isLt⟩ 1).symm
  simp only [hstage]
  rw [sum_pair S hlab a b k (fun u => cholRec (cls (eMat S) (eTr S))
    (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K)) (eIdx k a b) u * sg (rSt S K ξ) 1 u)]
  have hterm : ∀ s : Fin k, (if cls S.mat S.tr s = cls S.mat S.tr k then
        cholRec (cls (eMat S) (eTr S)) (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K))
          (eIdx k a b) (eIdx s a b) * sg (rSt S K ξ) 1 (eIdx s a b) else 0)
      = (Real.sqrt (S.dI (S.mat k)))⁻¹
        * if cls S.mat S.tr s = cls S.mat S.tr k then bChol S K b k s * bDir S K b ξ s else 0 := by
    intro s
    by_cases hs : cls S.mat S.tr s = cls S.mat S.tr k
    · have hsk : (s : ℕ) < k := s.isLt
      rw [if_pos hs, if_pos hs, hchol k s hk rfl, dir_eIdx_gen S hPL hlab ξ s a b
        ((S.outD_eq_of_cls hs).1 ▸ ha) ((S.outD_eq_of_cls hs).2 ▸ hb)
        ⟨eIdx k a b, Finset.mem_Ioo.2 ⟨eIdx_lt_eIdx_of_lt hsk _ _ _ _, eIdx_lt hk _ _⟩,
          (eMat_eq_of_cls S hlab a b hs).symm⟩]
      ring
    · rw [if_neg hs, if_neg hs, mul_zero]
  rw [Finset.sum_congr rfl fun s _ => hterm s, ← Finset.mul_sum, bRes]
  ring

/-- **The pair residual is the channel residual.** The embedded limit Gram-Schmidt residual of the pair (k; a, b) is
    res_k(b) / √(dI w) for every output channel a (the class of (k; a, b) is the copy of k's class at channel b). -/
theorem rect_res_channel' (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a : Fin (S.outD k))
    (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    resStar (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (eIdx k (S.chO k a) (S.chI k b))
        (fun i => ξ (Fin.castLE (eIdx_lt hk _ _).le i))
      = bRes S K k (S.chI k b) ξ / Real.sqrt (S.dI (S.mat k)) :=
  res_eIdx_gen S hPL hlab hk _ _ a.isLt b.isLt ξ

end TensorEngine.Blocks
