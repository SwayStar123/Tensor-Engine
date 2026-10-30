/- Rectangular-class Ż: within-channel-sum invariance. A perturbation δ of the Gaussian row supported on the pairs
   (t; b, ·) of one matrix and orientation at one output channel b, whose Gaussian parts add to zero over the input
   channels of every use, shifts each embedded G-var by exactly its Gaussian part (`zG_decomp`: the G-var is the Gaussian
   part plus a combination of the earlier directions), leaves every direction fixed (a direction reads the rows only
   through the assembled block rows, `asmRow`, whose channel sums δ does not change) and so leaves the block residual
   `bRes` unchanged. -/
import TensorEngine.Proofs.Blocks.RectZdot.Channel

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX

variable {D : ℕ} (S : Spec D)

/-- The support of a perturbation: pairs (t; b, ·) of the uses t < k of one matrix and orientation, at the output
    channel b. -/
abbrev ChanSupp {K : ℕ} (k : ℕ) (b : Fin D) (w : Fin S.M) (o : Bool) (δ : Fin (K * (D * D)) → ℝ) : Prop :=
  ∀ i, δ i ≠ 0 → ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t b (S.chI t a) ∧ t < k ∧ S.mat t = w ∧
    S.tr t = o ∧ (b : ℕ) < S.outD t

/-! ### The Gaussian part of a perturbation -/

/-- Pairs of one class have the same matrix, orientation and channels (needs distinct labels). -/
lemma eq_of_cls_eIdx (hlab : LabInj S) {t t' : ℕ} {a b a' b' : Fin D}
    (h : cls (eMat S) (eTr S) (eIdx t a b) = cls (eMat S) (eTr S) (eIdx t' a' b')) :
    S.mat t = S.mat t' ∧ S.tr t = S.tr t' ∧ a = a' ∧ b = b' := by
  rw [cls_eq_iff] at h
  simp only [eMat_eIdx, eTr_eIdx] at h
  obtain ⟨h1, h2⟩ := h
  obtain ⟨hw, ha, hb⟩ := hlab _ _ _ _ _ _ h1
  rw [h2] at ha hb
  refine ⟨hw, h2, ?_⟩
  cases htr : S.tr t' <;> simp only [htr, Bool.false_eq_true, if_false, if_true] at ha hb
  · exact ⟨ha, hb⟩
  · exact ⟨hb, ha⟩

lemma Spec.inD_eq_of_mat_tr {t t' : ℕ} (hw : S.mat t = S.mat t') (ht : S.tr t = S.tr t') : S.inD t = S.inD t' :=
  (S.outD_eq_of_cls ((cls_eq_iff S.mat S.tr).2 ⟨hw, ht⟩)).2

/-- The Gaussian part of the pair (t; a, b') of a perturbation vanishes unless the pair lies in the support's channel. -/
lemma eGauss_eq_zero (hlab : LabInj S) {K k : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool}
    {δ : Fin (K * (D * D)) → ℝ} (hsupp : ChanSupp S k b w o δ) (t : ℕ) (a b' : Fin D)
    (h : ¬ (a = b ∧ (b' : ℕ) < S.inD t)) : eGauss S K (eIdx t a b') δ = 0 := by
  unfold eGauss
  refine Finset.sum_eq_zero fun u _ => ?_
  split_ifs with hu
  · by_cases hδ : δ u = 0
    · rw [hδ, mul_zero]
    · obtain ⟨t', a'', hu', -, -, -, -⟩ := hsupp u hδ
      rw [hu'] at hu
      obtain ⟨hw, htr, hab, hbb⟩ := eq_of_cls_eIdx S hlab hu.2
      refine absurd ⟨hab.symm, ?_⟩ h
      rw [← hbb, ← S.inD_eq_of_mat_tr hw htr]
      exact a''.isLt
  · rfl

/-- The Gaussian parts of one block's channel a over its input channels sum to zero. -/
lemma sum_eGauss_row (hlab : LabInj S) {K k : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool}
    {δ : Fin (K * (D * D)) → ℝ} (hsupp : ChanSupp S k b w o δ) (t : ℕ) (hsum : bGauss S K t b δ = 0)
    (a : Fin D) : ∑ b' : Fin D, eGauss S K (eIdx t a b') δ = 0 := by
  by_cases hab : a = b
  · subst hab
    have : ∀ b' : Fin D, eGauss S K (eIdx t a b') δ = if (b' : ℕ) < S.inD t then eGauss S K (eIdx t a b') δ else 0 := by
      intro b'
      split_ifs with hb
      · rfl
      · exact eGauss_eq_zero S hlab hsupp t a b' fun h => hb h.2
    rw [Finset.sum_congr rfl fun b' _ => this b']
    rw [sum_fin_pad (S.inD t) (S.inD_le t) fun b' => eGauss S K (eIdx t a b') δ]
    exact hsum
  · exact Finset.sum_eq_zero fun b' _ => eGauss_eq_zero S hlab hsupp t a b' fun h => hab h.1

lemma eGauss_add (K e : ℕ) (ξ δ : Fin (K * (D * D)) → ℝ) :
    eGauss S K e (ξ + δ) = eGauss S K e ξ + eGauss S K e δ := by
  unfold eGauss
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun u _ => ?_
  split_ifs
  · simp only [Pi.add_apply, mul_add]
  · exact (add_zero 0).symm

/-- The Gaussian part as a sum over the earlier uses and the pivot. -/
lemma eGauss_eq {K e : ℕ} (he : e < K * (D * D)) (ξ : Fin (K * (D * D)) → ℝ) :
    eGauss S K e ξ = (∑ s : Fin e, if cls (eMat S) (eTr S) s = cls (eMat S) (eTr S) e then
        GenX.pg (rθ S K) 0 e s * eg ξ s else 0) + GenX.pg (rθ S K) 0 e e * eg ξ e := by
  set g : ℕ → ℝ := fun u => if u ≤ e ∧ cls (eMat S) (eTr S) u = cls (eMat S) (eTr S) e then
    GenX.pg (rθ S K) 0 e u * eg ξ u else 0 with hg
  have h1 : eGauss S K e ξ = ∑ u : Fin (K * (D * D)), g u := by
    unfold eGauss
    refine Finset.sum_congr rfl fun u _ => ?_
    simp only [hg, eg_of_lt]
  rw [h1, ← sum_fin_extend (Nat.succ_le_of_lt he) g (fun t ht => by simp only [hg]; rw [if_neg]; omega),
    Fin.sum_univ_castSucc]
  congr 1
  · refine Finset.sum_congr rfl fun s _ => ?_
    simp only [hg, Fin.coe_castSucc]
    have : (s : ℕ) ≤ e := s.isLt.le
    simp [this]
  · simp [hg]

/-! ### The shift of the embedded row state -/

lemma eIdx_lt_succ (t : ℕ) (a b : Fin D) : eIdx t a b < (t + 1) * (D * D) := by
  have hlt : (b : ℕ) + D * (a : ℕ) < D * D := by
    have hb := b.isLt
    have ha := a.isLt
    calc (b : ℕ) + D * a < D + D * a := by omega
      _ = D * (a + 1) := by ring
      _ ≤ D * D := Nat.mul_le_mul_left D ha
  unfold eIdx
  nlinarith

/-- The G-var of instruction e is its Gaussian part plus a combination of the earlier directions. -/
lemma zG_eq (hPL : BlockPL S) {K e : ℕ} (he : e < K * (D * D)) (ξ : Fin (K * (D * D)) → ℝ) :
    GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ ⟨e, he⟩
      = eGauss S K e ξ + ∑ t : Fin e, if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) e then
          cxU (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D)) e t * sg (rSt S K ξ) 1 t
        else 0 := by
  rw [zG_decomp (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (jointPL_eφ S hPL) le_rfl he ξ, eGauss_eq S he, add_assoc]

lemma asmRow_eq_zero {N : ℕ} (u : Fin N → ℝ) {t : ℕ} (h : N ≤ t * (D * D)) : asmRow D u t = 0 := by
  funext a
  unfold asmRow
  refine Finset.sum_eq_zero fun b _ => ?_
  unfold rd
  rw [dif_neg (by omega)]

/-- The assembled block t moves by the channel sums of the Gaussian parts, which vanish. -/
lemma asmRow_shift (hlab : LabInj S) {K k : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool}
    {δ : Fin (K * (D * D)) → ℝ} (hsupp : ChanSupp S k b w o δ) {t : ℕ} (hsum : bGauss S K t b δ = 0)
    (htK : t < K) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (hB : ∀ e : Fin (K * (D * D)), (e : ℕ) < (t + 1) * (D * D) →
      GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ' e
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ e + eGauss S K e δ) :
    asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t
      = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t := by
  funext a
  unfold asmRow
  have hpt : ∀ b' : Fin D,
      rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') (t * (D * D) + ((b' : ℕ) + D * (a : ℕ)))
        = rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (t * (D * D) + ((b' : ℕ) + D * (a : ℕ)))
          + eGauss S K (eIdx t a b') δ := by
    intro b'
    have hlt : t * (D * D) + ((b' : ℕ) + D * (a : ℕ)) < K * (D * D) := eIdx_lt htK a b'
    unfold rd
    rw [dif_pos hlt, dif_pos hlt]
    exact hB ⟨eIdx t a b', hlt⟩ (eIdx_lt_succ t a b')
  rw [Finset.sum_congr rfl fun b' _ => hpt b', Finset.sum_add_distrib, sum_eGauss_row S hlab hsupp t hsum a, add_zero]

lemma eφ_asm (e : ℕ) (m' u u' : Fin e → ℝ) (h : ∀ t < e / (D * D), asmRow D u t = asmRow D u' t) :
    eφ S e m' u = eφ S e m' u' := by
  unfold eφ
  split_ifs
  · have : (fun t : Fin (e / (D * D)) => asmRow D u t) = fun t : Fin (e / (D * D)) => asmRow D u' t := funext fun t => h t t.isLt
    rw [this]
  · rfl

/-- The embedded input of instruction e reads the G-vars only through the assembled blocks below it. -/
lemma inpM_shift {K e : ℕ} (hle : e ≤ K * (D * D)) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (hasm : ∀ t, (t + 1) * (D * D) ≤ e →
      asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) :
    inpM (eσ S) (eφ S) (rθ S K) (K * (D * D)) e
        (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ')
      = inpM (eσ S) (eφ S) (rθ S K) (K * (D * D)) e
        (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) := by
  unfold inpM
  rw [dif_pos hle, dif_pos hle]
  congr 1
  refine eφ_asm S _ _ _ _ fun t ht => ?_
  have h1 : (t + 1) * (D * D) ≤ e :=
    (Nat.le_div_iff_mul_le (Nat.mul_pos S.hD S.hD)).1 (Nat.succ_le_of_lt ht)
  rw [asmRow_restrict hle _ h1, asmRow_restrict hle _ h1]
  exact hasm t h1

/-- The induction behind `rows_shift_pre`: below k D², each direction is unchanged and each G-var moves by its Gaussian
    part. -/
lemma shift_aux (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool}
    {δ : Fin (K * (D * D)) → ℝ} (hsupp : ChanSupp S k b w o δ) (hsum : ∀ t < k, bGauss S K t b δ = 0)
    (ξ : Fin (K * (D * D)) → ℝ) :
    ∀ n, ∀ e : Fin (K * (D * D)), (e : ℕ) = n → n < k * (D * D) →
      sg (rSt S K (ξ + δ)) 1 e = sg (rSt S K ξ) 1 e ∧
      GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ) e
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ e + eGauss S K e δ := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro e hen hnk
  obtain ⟨e0, he0⟩ := e
  simp only at hen
  subst hen
  have hdir : ∀ t < e0, sg (rSt S K (ξ + δ)) 1 t = sg (rSt S K ξ) 1 t := fun t ht =>
    (ih t ht ⟨t, ht.trans he0⟩ rfl (ht.trans hnk)).1
  have hB : ∀ e' : Fin (K * (D * D)), (e' : ℕ) < e0 →
      GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ) e'
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ e' + eGauss S K e' δ :=
    fun e' he' => (ih e' he' e' rfl (he'.trans hnk)).2
  have hasm : ∀ t, (t + 1) * (D * D) ≤ e0 →
      asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ)) t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t := by
    intro t ht
    have htk : t < k := by
      by_contra h
      have := Nat.mul_le_mul_right (D * D) (not_lt.1 h)
      nlinarith
    have htK : t < K := by
      by_contra h
      have := Nat.mul_le_mul_right (D * D) (not_lt.1 h)
      nlinarith
    exact asmRow_shift S hlab hsupp (hsum t htk) htK ξ (ξ + δ) fun e' he' => hB e' (he'.trans_le ht)
  have hsame : (∑ t : Fin e0, if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) e0 then
        cxU (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D)) e0 t
          * sg (rSt S K (ξ + δ)) 1 t else 0)
      = ∑ t : Fin e0, if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) e0 then
        cxU (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D)) e0 t
          * sg (rSt S K ξ) 1 t else 0 :=
    Finset.sum_congr rfl fun t _ => by rw [hdir t t.isLt]
  refine ⟨?_, ?_⟩
  · show sg (rSt S K (ξ + δ)) 1 e0 = sg (rSt S K ξ) 1 e0
    rw [sg_dir_rec (eMat S) (eTr S) (eσ S) (eφ S) he0 (rθ S K) (ξ + δ),
      sg_dir_rec (eMat S) (eTr S) (eσ S) (eφ S) he0 (rθ S K) ξ, inpM_shift S he0.le ξ (ξ + δ) hasm]
    have hsame2 : (∑ t : Fin e0, if cls (eMat S) (eTr S) t = cls (eMat S) (eTr S) e0 then
          GenX.pg (rθ S K) 0 e0 t * sg (rSt S K (ξ + δ)) 1 t else 0)
        = ∑ t : Fin e0, if cls (eMat S) (eTr S) t = cls (eMat S) (eTr S) e0 then
          GenX.pg (rθ S K) 0 e0 t * sg (rSt S K ξ) 1 t else 0 :=
      Finset.sum_congr rfl fun t _ => by rw [hdir t t.isLt]
    rw [hsame2]
  · rw [zG_eq S hPL he0 (ξ + δ), zG_eq S hPL he0 ξ, eGauss_add, hsame]
    ring

/-- **Prefix form of the shift.** δ supported on the pairs (t; b, ·) of the uses t < k of one matrix and orientation,
    with `bGauss t b δ = 0` for t < k: below k D² each embedded G-var moves by exactly its Gaussian part, each
    direction is fixed, and the assembled blocks t < k are unchanged (later blocks may move). -/
theorem rows_shift_pre (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool}
    {δ : Fin (K * (D * D)) → ℝ} (hsupp : ChanSupp S k b w o δ) (hsum : ∀ t < k, bGauss S K t b δ = 0)
    (ξ : Fin (K * (D * D)) → ℝ) :
    (∀ e : Fin (K * (D * D)), (e : ℕ) < k * (D * D) →
      GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ) e
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ e + eGauss S K e δ) ∧
    (∀ e : Fin (K * (D * D)), (e : ℕ) < k * (D * D) → sg (rSt S K (ξ + δ)) 1 e = sg (rSt S K ξ) 1 e) ∧
    (∀ t < k, asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ)) t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) := by
  have aux := shift_aux S hPL hlab hsupp hsum ξ
  refine ⟨fun e he => (aux e e rfl he).2, fun e he => (aux e e rfl he).1, fun t htk => ?_⟩
  by_cases htK : t < K
  · exact asmRow_shift S hlab hsupp (hsum t htk) htK ξ (ξ + δ) fun e he =>
      (aux e e rfl (he.trans_le (Nat.mul_le_mul_right _ (Nat.succ_le_of_lt htk)))).2
  · rw [asmRow_eq_zero _ (Nat.mul_le_mul_right _ (not_lt.1 htK)), asmRow_eq_zero _ (Nat.mul_le_mul_right _ (not_lt.1 htK))]

/-! ### The block residual -/

lemma bInp_of_asm {K k : ℕ} (b : Fin D) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (h : ∀ t < k, asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) :
    bInp S K k b ξ' = bInp S K k b ξ := by
  unfold bInp
  have : (fun t : Fin k => asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t)
      = fun t : Fin k => asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t :=
    funext fun t => h t t.isLt
  rw [this]

lemma bDir_of_asm {K k : ℕ} (b : Fin D) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (h : ∀ t < k, asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) :
    ∀ s, s < k → bDir S K b ξ' s = bDir S K b ξ s := by
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ih =>
  intro hs
  rw [bDir.eq_1 S K b ξ' s, bDir.eq_1 S K b ξ s, bInp_of_asm S b ξ ξ' fun t ht => h t (ht.trans hs)]
  have hsum : (∑ u : Fin s, if cls S.mat S.tr u = cls S.mat S.tr s then
        bChol S K b s u * bDir S K b ξ' u else 0)
      = ∑ u : Fin s, if cls S.mat S.tr u = cls S.mat S.tr s then bChol S K b s u * bDir S K b ξ u else 0 :=
    Finset.sum_congr rfl fun u _ => by rw [ih u u.isLt (u.isLt.trans hs)]
  rw [hsum]

/-- The block residual of k reads the rows only through the assembled blocks t < k. -/
lemma bRes_of_asm {K : ℕ} (k : ℕ) (b' : Fin D) (ξ ξ' : Fin (K * (D * D)) → ℝ)
    (h : ∀ t < k, asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ') t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) :
    bRes S K k b' ξ' = bRes S K k b' ξ := by
  unfold bRes
  rw [bInp_of_asm S b' ξ ξ' h]
  congr 1
  exact Finset.sum_congr rfl fun s _ => by rw [bDir_of_asm S b' ξ ξ' h s s.isLt]

/-! ### The statements -/

lemma chanSupp_of_supp {K : ℕ} {b : Fin D} {w : Fin S.M} {o : Bool} {δ : Fin (K * (D * D)) → ℝ}
    (hsupp : ∀ i, δ i ≠ 0 → ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t b (S.chI t a) ∧ S.mat t = w ∧
      S.tr t = o ∧ (b : ℕ) < S.outD t) : ChanSupp S K b w o δ := by
  intro i hi
  obtain ⟨t, a, hit, hw, ho, hb⟩ := hsupp i hi
  refine ⟨t, a, hit, ?_, hw, ho, hb⟩
  have h1 : t * (D * D) ≤ i := hit ▸ le_eIdx t _ _
  have h2 := i.isLt
  exact Nat.lt_of_mul_lt_mul_right (h1.trans_lt h2)

lemma rows_shift (hPL : BlockPL S) (hlab : LabInj S) {K : ℕ} (b : Fin D) (w : Fin S.M) (o : Bool)
    (δ : Fin (K * (D * D)) → ℝ)
    (hsupp : ∀ i, δ i ≠ 0 → ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t b (S.chI t a) ∧ S.mat t = w ∧
      S.tr t = o ∧ (b : ℕ) < S.outD t)
    (hsum : ∀ t, bGauss S K t b δ = 0) (ξ : Fin (K * (D * D)) → ℝ) :
    (∀ e : Fin (K * (D * D)), GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ) e
        = GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ e + eGauss S K e δ) ∧
    (∀ e : Fin (K * (D * D)), sg (rSt S K (ξ + δ)) 1 e = sg (rSt S K ξ) 1 e) ∧
    (∀ t : ℕ, asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (ξ + δ)) t
        = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) t) := by
  obtain ⟨h1, h2, h3⟩ := rows_shift_pre S hPL hlab (chanSupp_of_supp S hsupp) (fun t _ => hsum t) ξ
  have hlt : ∀ e : Fin (K * (D * D)), (e : ℕ) < K * (D * D) := fun e => e.isLt
  refine ⟨fun e => h1 e (hlt e), fun e => h2 e (hlt e), fun t => ?_⟩
  by_cases htK : t < K
  · exact h3 t htK
  · rw [asmRow_eq_zero _ (Nat.mul_le_mul_right _ (not_lt.1 htK)), asmRow_eq_zero _ (Nat.mul_le_mul_right _ (not_lt.1 htK))]

lemma bRes_shift (hPL : BlockPL S) (hlab : LabInj S) {K : ℕ} (b : Fin D) (w : Fin S.M) (o : Bool)
    (δ : Fin (K * (D * D)) → ℝ)
    (hsupp : ∀ i, δ i ≠ 0 → ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t b (S.chI t a) ∧ S.mat t = w ∧
      S.tr t = o ∧ (b : ℕ) < S.outD t)
    (hsum : ∀ t, bGauss S K t b δ = 0) (k : ℕ) (b' : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bRes S K k b' (ξ + δ) = bRes S K k b' ξ :=
  bRes_of_asm S k b' ξ (ξ + δ) fun t _ => (rows_shift S hPL hlab b w o δ hsupp hsum ξ).2.2 t

/-- **Prefix form.** δ supported on the pairs (t; b, ·) of the uses t < k only, with `bGauss t b δ = 0` for t < k. -/
lemma bRes_shift_prefix (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (b : Fin D) (w : Fin S.M) (o : Bool)
    (δ : Fin (K * (D * D)) → ℝ)
    (hsupp : ∀ i, δ i ≠ 0 → ∃ (t : ℕ) (a : Fin (S.inD t)), (i : ℕ) = eIdx t b (S.chI t a) ∧ t < k ∧
      S.mat t = w ∧ S.tr t = o ∧ (b : ℕ) < S.outD t)
    (hsum : ∀ t < k, bGauss S K t b δ = 0) (b' : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    bRes S K k b' (ξ + δ) = bRes S K k b' ξ :=
  bRes_of_asm S k b' ξ (ξ + δ) (rows_shift_pre S hPL hlab hsupp hsum ξ).2.2

end TensorEngine.Blocks
