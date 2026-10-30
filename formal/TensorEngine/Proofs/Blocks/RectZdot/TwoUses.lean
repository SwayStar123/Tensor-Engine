/- Rectangular-class Ż: the recursion across two correlated opposite uses (`pr2Spec`). Wᵀ c and Wᵀ (g + c) are two uses
   of one class (the channel profile c = (1, 2), g standard Gaussian per channel, from a third matrix); the forward
   use of W reads their sum. The per-channel Gram of the two inputs at channel a is [[c², c²], [c², 1 + c²]], so the
   per-channel Cholesky factor is [[c, 0], [c, 1]], the directions c/c = 1 and g, and the block coefficients (2c, 1);
   the class-normalised Gram [[5/2, 5/2], [5/2, 7/2]] has Cholesky factor [[√(5/2), 0], [√(5/2), 1]], and the class
   normal equations (`cChol_cZdotC`) give the class coefficients (√10, 1). -/
import TensorEngine.Proofs.Blocks.RectZdot.Profile
import TensorEngine.Proofs.Blocks.RectZdot.Class

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)


section Gen

variable {D : ℕ} (S : Spec D)

/-! ### Rows of a use with no earlier opposite use -/

/-- The row of a pair of a use with no earlier opposite use is its Gaussian part. -/
lemma zG_eq_eGauss (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hnopp : ∀ s < k, ¬ OppUse S s k) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (eIdx k a b) = eGauss S K (eIdx k a b) ξ := by
  have he := eIdx_lt hk a b
  rw [rd, dif_pos he, zG_eq S hPL he ξ, Finset.sum_eq_zero, add_zero]
  intro t _
  rw [if_neg]
  intro h
  obtain ⟨s, a', b', hts⟩ := exists_eIdx S.hD (t : ℕ)
  rw [hts, cls_eq_opp_iff] at h
  simp only [eMat_eIdx, eTr_eIdx] at h
  obtain ⟨h1, h2⟩ := h
  have hmat := (hlab _ _ _ _ _ _ h1).1
  have hsk : s ≤ k := by
    by_contra hc
    have : eIdx s a' b' < eIdx k a b := hts ▸ t.isLt
    exact absurd this (not_lt.2 (eIdx_lt_eIdx_of_lt (not_le.1 hc) _ _ _ _).le)
  rcases hsk.eq_or_lt with rfl | hlt
  · exact h2 rfl
  · exact hnopp s hlt ((cls_eq_opp_iff S.mat S.tr).2 ⟨hmat, h2⟩)

/-- A Cholesky row whose Gram row vanishes is zero. -/
lemma cholRec_row_zero {M : ℕ} (c : ℕ → Fin M) (Γ : ℕ → ℕ → ℝ) (e : ℕ) (h : ∀ v, Γ e v = 0) :
    ∀ u, cholRec c Γ e u = 0 := by
  intro u
  induction u using Nat.strong_induction_on with
  | _ u ih =>
  rcases lt_trichotomy u e with hu | rfl | hu
  · by_cases hm : c u = c e
    · rw [cholRec_lt_same c Γ hu hm, h u, Finset.sum_eq_zero fun t _ => ?_]
      · simp
      · by_cases ht : c t = c e
        · rw [if_pos ht, ih t t.isLt, mul_zero]
        · rw [if_neg ht]
    · exact cholRec_lt_ne c Γ hu hm
  · rw [cholRec_diag, h, Finset.sum_eq_zero fun t _ => ?_]
    · simp
    · by_cases ht : c t = c u
      · rw [if_pos ht, ih t t.isLt]
        simp
      · rw [if_neg ht]
  · exact cholRec_gt c Γ hu

/-- The Gaussian part of a padding pair vanishes. -/
lemma eGauss_pad (hPL : BlockPL S) {K k : ℕ} (hk : k < K) (a b : Fin D)
    (hp : ¬ ((a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    eGauss S K (eIdx k a b) ξ = 0 := by
  have hpg : ∀ u ≤ eIdx k a b, GenX.pg (rθ S K) 0 (eIdx k a b) u = 0 := by
    intro u hu
    rw [pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) (jointPL_eφ S hPL) (eIdx_lt hk a b) hu]
    exact cholRec_row_zero _ _ _ (fun v => by simp [GenX.gramG, inpM_pad S k a b hp]) u
  rw [eGauss_eq S (eIdx_lt hk a b) ξ, Finset.sum_eq_zero fun s _ => ?_, hpg _ le_rfl]
  · simp
  · split_ifs
    · rw [hpg s s.isLt.le, zero_mul]
    · rfl

/-- The assembled row of a use with no earlier opposite use is the Gaussian part of its channel. -/
lemma asmRow_gauss (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (hnopp : ∀ s < k, ¬ OppUse S s k)
    (b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) k b = bGauss S K k b ξ := by
  unfold asmRow bGauss
  have h1 : ∀ c : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
      (k * (D * D) + ((c : ℕ) + D * (b : ℕ)))
      = if (c : ℕ) < S.inD k then eGauss S K (eIdx k b c) ξ else 0 := by
    intro c
    have : k * (D * D) + ((c : ℕ) + D * (b : ℕ)) = eIdx k b c := rfl
    rw [this, zG_eq_eGauss S hPL hlab hk hnopp b c ξ]
    by_cases hc : (c : ℕ) < S.inD k
    · rw [if_pos hc]
    · rw [if_neg hc]
      exact eGauss_pad S hPL hk b c (fun h => hc h.2) ξ
  rw [Finset.sum_congr rfl fun c _ => h1 c,
    sum_fin_pad (S.inD k) (S.inD_le k) fun c => eGauss S K (eIdx k b c) ξ]

lemma bRes_first {K k : ℕ} (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) : bRes S K k b ξ = bInp S K k b ξ := by
  unfold bRes
  rw [Finset.sum_eq_zero, sub_zero]
  intro s _
  rw [if_neg (hfirst s s.isLt)]

lemma not_cls_of_lt' (hlab : LabInj S) {k : ℕ} (a b : Fin D)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) {t : ℕ} (ht : t < eIdx k a b) :
    cls (eMat S) (eTr S) t ≠ cls (eMat S) (eTr S) (eIdx k a b) := not_cls_of_lt S hlab a b hfirst ht

/-- The Ż part of a pair of a first use of its class: the covariance with the input is the Ż coefficient inside the
    block sizes and vanishes on padding pairs. -/
lemma zdot_part_gen (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (a : Fin (S.outD k)) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    (∑ t : Fin (eIdx k (S.chO k a) b), if cls (eMat S) (eTr S) t
        = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b) then
        cxU (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (K * (D * D)) (eIdx k (S.chO k a) b) t
          * sg (rSt S K ξ) 1 t else 0)
      = if (b : ℕ) < S.inD k then ∑ t : Fin (eIdx k (S.chO k a) b),
        if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b) then
          eZdotC S K (eIdx k (S.chO k a) b) t * sg (rSt S K ξ) 1 t else 0 else 0 := by
  have he := eIdx_lt hk (S.chO k a) b
  by_cases hb : (b : ℕ) < S.inD k
  · rw [if_pos hb]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases hc : cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b)
    · rw [if_pos hc, if_pos hc, cxU_eq (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (jointPL_eφ S hPL) he t.isLt hc,
        Finset.sum_eq_zero fun s _ => if_neg (not_cls_of_lt S hlab (S.chO k a) b hfirst s.isLt), add_zero,
        eZdotC_eq_pg S he t.isLt]
    · rw [if_neg hc, if_neg hc]
  · rw [if_neg hb]
    refine Finset.sum_eq_zero fun t _ => ?_
    split_ifs
    · have hp : ¬ (((S.chO k a : Fin D) : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k) := fun h => hb h.2
      simp only [cxU, inpM_pad S k _ _ hp, mul_zero, integral_zero, zero_mul]
    · rfl

/-- The assembled row of a first use of its class: Gaussian parts plus the Ż term. -/
lemma asmRow_gen (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) k (S.chO k a)
      = (∑ b : Fin D, eGauss S K (eIdx k (S.chO k a) b) ξ) + bZdot S K k (S.chO k a) ξ := by
  have h1 : ∀ b : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
      (eIdx k (S.chO k a) b)
      = eGauss S K (eIdx k (S.chO k a) b) ξ
        + if (b : ℕ) < S.inD k then ∑ t : Fin (eIdx k (S.chO k a) b),
          if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b) then
            eZdotC S K (eIdx k (S.chO k a) b) t * sg (rSt S K ξ) 1 t else 0 else 0 := by
    intro b
    have he := eIdx_lt hk (S.chO k a) b
    rw [rd, dif_pos he, zG_eq S hPL he ξ, ← zdot_part_gen S hPL hlab hk hfirst a b ξ]
  show ∑ b : Fin D, rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ)
    (eIdx k (S.chO k a) b) = _
  rw [Finset.sum_congr rfl fun b _ => h1 b, Finset.sum_add_distrib]
  congr 1
  rw [sum_fin_pad (S.inD k) (S.inD_le k) fun b => ∑ t : Fin (eIdx k (S.chO k a) b),
    if cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b) then
      eZdotC S K (eIdx k (S.chO k a) b) t * sg (rSt S K ξ) 1 t else 0]
  rfl

/-- **The observable of a first use**: the limit of channel a is the mean of the Ż term (the Gaussian parts are
    centred). -/
lemma blockLimit_gen (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (a : Fin (S.outD k))
    (hint : Integrable (fun ξ : Fin (K * (D * D)) → ℝ => bZdot S K k (S.chO k a) ξ) (stdPi (K * (D * D)))) :
    blockLimit S K (fun r => r ⟨k, hk⟩ (S.chO k a)) = ∫ ξ, bZdot S K k (S.chO k a) ξ ∂(stdPi (K * (D * D))) := by
  have hG : ∀ ξ : Fin (K * (D * D)) → ℝ, (∑ b : Fin D, eGauss S K (eIdx k (S.chO k a) b) ξ)
      = ∑ b : Fin D, GenX.pg (rθ S K) 0 (eIdx k (S.chO k a) b) (eIdx k (S.chO k a) b)
        * rd ξ (eIdx k (S.chO k a) b) :=
    fun ξ => Finset.sum_congr rfl fun b _ => eGauss_first S hlab hk _ b hfirst ξ
  have h1 : ∀ ξ : Fin (K * (D * D)) → ℝ, blockZ S K ξ ⟨k, hk⟩ (S.chO k a)
      = (∑ b : Fin D, GenX.pg (rθ S K) 0 (eIdx k (S.chO k a) b) (eIdx k (S.chO k a) b)
        * rd ξ (eIdx k (S.chO k a) b)) + bZdot S K k (S.chO k a) ξ := fun ξ => by
    rw [← hG ξ, ← asmRow_gen S hPL hlab hk hfirst a ξ]
    rfl
  unfold blockLimit
  simp only [h1]
  rw [integral_add (integrable_finset_sum _ fun b _ => (integrable_rd _ _).const_mul _) hint,
    integral_finset_sum _ fun b _ => (integrable_rd _ _).const_mul _]
  simp [integral_const_mul, integral_rd]

/-- The row at a pair of a first use of its class, with no earlier opposite use, is its pivot times its coordinate. -/
lemma zG_first_pair (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (hnopp : ∀ s < k, ¬ OppUse S s k) (a b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (eIdx k a b)
      = (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then (Real.sqrt (S.dI (S.mat k)))⁻¹ * bChol S K b k k else 0)
        * rd ξ (eIdx k a b) := by
  rw [zG_eq_eGauss S hPL hlab hk hnopp a b ξ, eGauss_first S hlab hk a b hfirst ξ,
    pg_diag_first S hPL hlab hk a b hfirst]
  by_cases hr : (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k
  · rw [if_pos hr, gram_pair S hk hk rfl a b hr.1 hr.2]
    have hc : bChol S K b k k = Real.sqrt (bGram S K b k k) := by
      unfold bChol
      rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hfirst t t.isLt), sub_zero]
    rw [hc, Real.sqrt_div' _ (Nat.cast_nonneg _), div_eq_inv_mul]
  · rw [if_neg hr]
    have : GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b) = 0 := by
      simp [GenX.gramG, inpM_pad S k a b hr]
    rw [this, Real.sqrt_zero, zero_mul]

/-- E[ξ_(w; c, a) Ẑ_t(c)] for opposite uses w, t of k: the transposed channel Cholesky entry over √(dI w). -/
lemma integral_rd_bGauss (hPL : BlockPL S) (hlab : LabInj S) {K k t w : ℕ} (hk : k < K) (ht : t < k)
    (hto : OppUse S t k) (hw : w < k) (b : Fin (S.inD k)) (a : Fin (S.outD k)) :
    ∫ ξ, rd ξ (eIdx w (S.chI k b) (S.chO k a)) * bGauss S K t (S.chI k b) ξ ∂(stdPi (K * (D * D)))
      = (Real.sqrt (S.dI (S.mat k)))⁻¹ *
        (if cls S.mat S.tr w = cls S.mat S.tr t then bChol S K (S.chO k a) t w else 0) := by
  simp only [bGauss_eq_lin S hPL hlab hk ht hto b]
  exact integral_rd_mul_lin (N := K * (D * D)) (Finset.univ : Finset (Fin (S.outD k) × Fin k))
    (fun q => (Real.sqrt (S.dI (S.mat k)))⁻¹ *
      if cls S.mat S.tr q.2 = cls S.mat S.tr t then bChol S K (S.chO k q.1) t q.2 else 0)
    (fun q => eIdx q.2 (S.chI k b) (S.chO k q.1)) (a, ⟨w, hw⟩) (Finset.mem_univ _)
    (fun q _ q' _ h => eIdx_chan_injective S _ h) (fun q _ => eIdx_lt (q.2.isLt.trans hk) _ _)

end Gen

section Two

variable (dI : ℕ)

/-! ### The program -/

lemma pr2_labInj : LabInj (pr2Spec dI) := by
  intro w w' a a' b b' h
  have h1 := finProdFinEquiv.injective h
  have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
  exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

lemma pr2_momentFree : BlockMomentFree (pr2Spec dI) := fun _ _ _ _ _ => rfl

lemma pr2_blockPL : BlockPL (pr2Spec dI) := by
  intro k
  refine ⟨fun b => ?_, PLx.const 0⟩
  show PLx (fun v : Fin (k + k * (2 + dI)) → ℝ =>
    if k = 0 then 1 else if k = 1 then prc b else if k = 2 then rdc (viewB v) 0 b + prc b
      else if k = 3 then rdc (viewB v) 1 b + rdc (viewB v) 2 b else 0)
  by_cases h0 : k = 0
  · simp only [if_pos h0]
    exact PLx.const _
  by_cases h1 : k = 1
  · simp only [if_neg h0, if_pos h1]
    exact PLx.const _
  by_cases h2 : k = 2
  · simp only [if_neg h0, if_neg h1, if_pos h2]
    exact (plx_rdc _ _ _ _).add (PLx.const _)
  by_cases h3 : k = 3
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_pos h3]
    exact (plx_rdc _ _ _ _).add (plx_rdc _ _ _ _)
  · simp only [if_neg h0, if_neg h1, if_neg h2, if_neg h3]
    exact PLx.const _

/-! ### The class structure and the inputs of `pr2Spec` -/

local notation "P2" => pr2Spec dI

/-- The assembled block row t of the limit of `pr2Spec` (K = 4). -/
abbrev pr2Row (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) (t : ℕ) (b : Fin (2 + dI)) : ℝ :=
  asmRow (2 + dI) (GenX.zG (eMat P2) (eTr P2) (eσ P2) (eφ P2) (4 * ((2 + dI) * (2 + dI))) (rθ P2 4) ξ) t b

lemma rdc_fin {D k : ℕ} (u : Fin k → Fin D → ℝ) (t : ℕ) (ht : t < k) (c : Fin D) : rdc u t c = u ⟨t, ht⟩ c := by
  simp [rdc, ht, c.isLt]

lemma pr2_opp_iff {s : ℕ} (hs : s < 3) : OppUse P2 s 3 ↔ (s = 1 ∨ s = 2) := by
  unfold OppUse
  rw [cls_eq_opp_iff]
  interval_cases s <;> simp [pr2Spec, Spec.mk']

lemma pr2_cls_12 : cls (P2).mat (P2).tr 1 = cls (P2).mat (P2).tr 2 := by
  rw [cls_eq_iff]
  simp [pr2Spec, Spec.mk']

lemma pr2_first3 : ∀ s < 3, cls (P2).mat (P2).tr s ≠ cls (P2).mat (P2).tr 3 := by
  intro s hs h
  rw [cls_eq_iff] at h
  interval_cases s <;> simp [pr2Spec, Spec.mk'] at h

lemma pr2_first0 : ∀ s < 0, cls (P2).mat (P2).tr s ≠ cls (P2).mat (P2).tr 0 := fun s hs => absurd hs (Nat.not_lt_zero s)

lemma pr2_nopp1 : ∀ s < 1, ¬ OppUse P2 s 1 := by
  intro s hs h
  unfold OppUse at h
  rw [cls_eq_opp_iff] at h
  obtain rfl : s = 0 := by omega
  simp [pr2Spec, Spec.mk'] at h

lemma pr2_nopp2 : ∀ s < 2, ¬ OppUse P2 s 2 := by
  intro s hs h
  unfold OppUse at h
  rw [cls_eq_opp_iff] at h
  interval_cases s <;> simp [pr2Spec, Spec.mk'] at h

lemma pr2_nopp0 : ∀ s < 0, ¬ OppUse P2 s 0 := fun s hs => absurd hs (Nat.not_lt_zero s)

lemma pr2_bInp0 (b : Fin (2 + dI)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) : bInp P2 4 0 b ξ = 1 := by
  simp [bInp]

lemma pr2_bInp1 (b : Fin (2 + dI)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) : bInp P2 4 1 b ξ = prc b := by
  simp [bInp]

lemma pr2_bInp2 (b : Fin (2 + dI)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bInp P2 4 2 b ξ = pr2Row dI ξ 0 b + prc b := by
  unfold bInp
  show 1 * (rdc (fun t : Fin 2 => pr2Row dI ξ t) 0 b + prc b) = _
  rw [rdc_fin _ 0 (by norm_num), one_mul]

lemma pr2_bInp3 (b : Fin (2 + dI)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bInp P2 4 3 b ξ = pr2Row dI ξ 1 b + pr2Row dI ξ 2 b := by
  unfold bInp
  show 1 * (rdc (fun t : Fin 3 => pr2Row dI ξ t) 1 b + rdc (fun t : Fin 3 => pr2Row dI ξ t) 2 b) = _
  rw [rdc_fin _ 1 (by norm_num), rdc_fin _ 2 (by norm_num), one_mul]

lemma pr2_bChol00 (c : Fin (2 + dI)) : bChol P2 4 c 0 0 = 1 := by
  unfold bChol
  rw [cholRec_diag]
  simp [bGram, pr2_bInp0]

/-- The Gaussian g of the first use, at channel b < 2: its own coordinate. -/
lemma pr2_asm0 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    pr2Row dI ξ 0 b = rd ξ (eIdx 0 b ⟨0, by omega⟩) := by
  unfold pr2Row asmRow
  have h1 : ∀ c : Fin (2 + dI), rd (GenX.zG (eMat P2) (eTr P2) (eσ P2) (eφ P2) (4 * ((2 + dI) * (2 + dI)))
      (rθ P2 4) ξ) (0 * ((2 + dI) * (2 + dI)) + ((c : ℕ) + (2 + dI) * (b : ℕ)))
      = if (c : ℕ) < 1 then rd ξ (eIdx 0 b c) else 0 := by
    intro c
    have : 0 * ((2 + dI) * (2 + dI)) + ((c : ℕ) + (2 + dI) * (b : ℕ)) = eIdx 0 b c := rfl
    rw [this, zG_first_pair P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num) (pr2_first0 dI) (pr2_nopp0 dI) b c ξ,
      pr2_bChol00]
    by_cases hc : (c : ℕ) < 1
    · rw [if_pos hc, if_pos ⟨hb, hc⟩]
      simp
    · rw [if_neg hc, if_neg (fun h => hc h.2), zero_mul]
  rw [Finset.sum_congr rfl fun c _ => h1 c, Finset.sum_eq_single (⟨0, by omega⟩ : Fin (2 + dI))]
  · simp
  · intro c _ hc
    rw [if_neg]
    intro h
    exact hc (Fin.ext (by simp at h ⊢; omega))
  · simp

lemma pr2_g_mean (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) :
    ∫ ξ, pr2Row dI ξ 0 b ∂(stdPi (4 * ((2 + dI) * (2 + dI)))) = 0 := by
  simp_rw [pr2_asm0 dI b hb]
  exact integral_rd _ _

lemma pr2_g_sq (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) :
    ∫ ξ, pr2Row dI ξ 0 b * pr2Row dI ξ 0 b ∂(stdPi (4 * ((2 + dI) * (2 + dI)))) = 1 := by
  simp_rw [pr2_asm0 dI b hb]
  rw [integral_rd_mul_rd, if_pos]
  exact ⟨rfl, eIdx_lt (by norm_num) _ _⟩

lemma pr2_g_integrable (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) :
    Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ => pr2Row dI ξ 0 b) (stdPi _) := by
  simp_rw [pr2_asm0 dI b hb]
  exact integrable_rd _ _

lemma pr2_g_sq_integrable (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) :
    Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ => pr2Row dI ξ 0 b * pr2Row dI ξ 0 b) (stdPi _) := by
  simp_rw [pr2_asm0 dI b hb]
  exact integrable_rd_mul _ _ _

/-! ### The per-channel Gram and Cholesky factor -/

lemma pr2_cls01 : cls (P2).mat (P2).tr 0 ≠ cls (P2).mat (P2).tr 1 := by
  intro h
  rw [cls_eq_iff] at h
  simp [pr2Spec, Spec.mk'] at h

lemma pr2_prc_pos (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : 0 < prc b := by
  unfold prc
  split_ifs with h0 h1
  · norm_num
  · norm_num
  · omega

lemma pr2_bGram11 (b : Fin (2 + dI)) : bGram P2 4 b 1 1 = prc b * prc b := by
  simp [bGram, pr2_bInp1]

lemma pr2_bGram12 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bGram P2 4 b 1 2 = prc b * prc b := by
  have e : ∀ ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ, bInp P2 4 1 b ξ * bInp P2 4 2 b ξ
      = prc b * pr2Row dI ξ 0 b + prc b * prc b := fun ξ => by
    rw [pr2_bInp1, pr2_bInp2]
    ring
  unfold bGram
  simp only [e]
  rw [integral_add ((pr2_g_integrable dI b hb).const_mul _) (integrable_const _), integral_const_mul,
    pr2_g_mean dI b hb]
  simp

lemma pr2_bGram21 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bGram P2 4 b 2 1 = prc b * prc b := by
  rw [← pr2_bGram12 dI b hb]
  unfold bGram
  simp only [mul_comm]

lemma pr2_bGram22 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bGram P2 4 b 2 2 = 1 + prc b * prc b := by
  have e : ∀ ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ, bInp P2 4 2 b ξ * bInp P2 4 2 b ξ
      = (pr2Row dI ξ 0 b * pr2Row dI ξ 0 b + (2 * prc b) * pr2Row dI ξ 0 b) + prc b * prc b := fun ξ => by
    rw [pr2_bInp2]
    ring
  unfold bGram
  simp only [e]
  have hi : Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ =>
      pr2Row dI ξ 0 b * pr2Row dI ξ 0 b + (2 * prc b) * pr2Row dI ξ 0 b) (stdPi _) :=
    (pr2_g_sq_integrable dI b hb).add ((pr2_g_integrable dI b hb).const_mul _)
  have hA : ∫ ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ,
      (pr2Row dI ξ 0 b * pr2Row dI ξ 0 b + (2 * prc b) * pr2Row dI ξ 0 b) ∂(stdPi _) = 1 := by
    rw [integral_add (pr2_g_sq_integrable dI b hb) ((pr2_g_integrable dI b hb).const_mul _), integral_const_mul,
      pr2_g_mean dI b hb, pr2_g_sq dI b hb]
    simp
  rw [integral_add hi (integrable_const _), hA]
  simp

lemma pr2_bChol11 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bChol P2 4 b 1 1 = prc b := by
  unfold bChol
  rw [cholRec_diag, Fin.sum_univ_one, Fin.val_zero, if_neg (pr2_cls01 dI), pr2_bGram11, sub_zero,
    Real.sqrt_mul_self (pr2_prc_pos dI b hb).le]

lemma pr2_bChol21 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bChol P2 4 b 2 1 = prc b := by
  unfold bChol
  rw [cholRec_lt_same _ _ (by norm_num : 1 < 2) (pr2_cls_12 dI), Fin.sum_univ_one, Fin.val_zero,
    if_neg (fun h => pr2_cls01 dI (h.trans (pr2_cls_12 dI).symm)),
    pr2_bGram21 dI b hb]
  have := pr2_bChol11 dI b hb
  unfold bChol at this
  rw [this]
  have := (pr2_prc_pos dI b hb).ne'
  field_simp
  simp

lemma pr2_bChol22 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) : bChol P2 4 b 2 2 = 1 := by
  have h21 := pr2_bChol21 dI b hb
  unfold bChol at h21 ⊢
  rw [cholRec_diag, Fin.sum_univ_two, Fin.val_zero, Fin.val_one,
    if_neg (fun h => pr2_cls01 dI (h.trans (pr2_cls_12 dI).symm)), if_pos (pr2_cls_12 dI), h21, pr2_bGram22 dI b hb]
  have : 1 + prc b * prc b - (0 + prc b ^ 2) = 1 := by ring
  rw [this, Real.sqrt_one]

lemma pr2_bDir1 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bDir P2 4 b ξ 1 = 1 := by
  rw [bDir.eq_1, Fin.sum_univ_one, Fin.val_zero, if_neg (pr2_cls01 dI), pr2_bChol11 dI b hb, pr2_bInp1]
  have := (pr2_prc_pos dI b hb).ne'
  field_simp
  simp

lemma pr2_bDir2 (b : Fin (2 + dI)) (hb : (b : ℕ) < 2) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bDir P2 4 b ξ 2 = bInp P2 4 2 b ξ - prc b := by
  rw [bDir.eq_1, Fin.sum_univ_two, Fin.val_zero, Fin.val_one,
    if_neg (fun h => pr2_cls01 dI (h.trans (pr2_cls_12 dI).symm)), if_pos (pr2_cls_12 dI), pr2_bChol22 dI b hb,
    pr2_bChol21 dI b hb, pr2_bDir1 dI b hb]
  simp

/-- The residual of the forward use is the sum of the Gaussian parts of the two transposed uses. -/
lemma pr2_bRes3 (b : Fin (2 + dI)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bRes P2 4 3 b ξ = bGauss P2 4 1 b ξ + bGauss P2 4 2 b ξ := by
  rw [bRes_first P2 (pr2_first3 dI) b ξ, pr2_bInp3]
  unfold pr2Row
  rw [asmRow_gauss P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num : 1 < 4) (pr2_nopp1 dI) b ξ,
    asmRow_gauss P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num : 2 < 4) (pr2_nopp2 dI) b ξ]

lemma pr2_opp1 : OppUse P2 1 3 := (pr2_opp_iff dI (by norm_num)).2 (Or.inl rfl)

lemma pr2_opp2 : OppUse P2 2 3 := (pr2_opp_iff dI (by norm_num)).2 (Or.inr rfl)

lemma pr2_nopp_0 : ¬ OppUse P2 0 3 := fun h => by
  rcases (pr2_opp_iff dI (by norm_num)).1 h with h | h <;> omega

/-- The projection of the residual on the pair (t; b, a). -/
lemma pr2_bProj3 {t : ℕ} (ht : t < 3) (a : Fin ((P2).outD 3)) (b : Fin ((P2).inD 3)) :
    bProj P2 4 3 t ((P2).chO 3 a) ((P2).chI 3 b)
      = (Real.sqrt ((P2).dI ((P2).mat 3)))⁻¹ *
        ((if cls (P2).mat (P2).tr t = cls (P2).mat (P2).tr 1 then bChol P2 4 ((P2).chO 3 a) 1 t else 0)
          + (if cls (P2).mat (P2).tr t = cls (P2).mat (P2).tr 2 then bChol P2 4 ((P2).chO 3 a) 2 t else 0)) := by
  have hPL := pr2_blockPL dI
  have hlab := pr2_labInj dI
  have hint : ∀ u : ℕ, Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ =>
      rd ξ (eIdx t ((P2).chI 3 b) ((P2).chO 3 a)) * bGauss P2 4 u ((P2).chI 3 b) ξ) (stdPi _) :=
    fun u => integrable_mul_plx (plx_rd _ _) (plx_bGauss P2 4 u _)
  unfold bProj
  simp only [pr2_bRes3, mul_add]
  rw [integral_add (hint 1) (hint 2),
    integral_rd_bGauss P2 hPL hlab (by norm_num : 3 < 4) (by norm_num : 1 < 3) (pr2_opp1 dI) ht b a,
    integral_rd_bGauss P2 hPL hlab (by norm_num : 3 < 4) (by norm_num : 2 < 3) (pr2_opp2 dI) ht b a]

lemma pr2_dI3 : (P2).dI ((P2).mat 3) = dI := rfl

lemma pr2_inD3 : (P2).inD 3 = dI := rfl

lemma pr2_outD3 : (P2).outD 3 = 2 := rfl

lemma pr2_chO_lt (a : Fin ((P2).outD 3)) : (((P2).chO 3 a : Fin (2 + dI)) : ℕ) < 2 := a.isLt

lemma pr2_bZdotC (hI : 0 < dI) {t : ℕ} (ht : t < 3) (ho : OppUse P2 t 3) (a : Fin ((P2).outD 3)) :
    bZdotC P2 4 3 t ((P2).chO 3 a)
      = (if cls (P2).mat (P2).tr t = cls (P2).mat (P2).tr 1 then bChol P2 4 ((P2).chO 3 a) 1 t else 0)
        + (if cls (P2).mat (P2).tr t = cls (P2).mat (P2).tr 2 then bChol P2 4 ((P2).chO 3 a) 2 t else 0) := by
  rw [(rect_zdot_coef P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num : 3 < 4) a).2 t ht ho]
  rw [Finset.sum_congr rfl fun b _ => pr2_bProj3 dI ht a b, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, pr2_inD3, pr2_dI3]
  have hd : (0 : ℝ) < dI := by exact_mod_cast hI
  have hp : 0 < Real.sqrt dI := Real.sqrt_pos.2 hd
  have hs := Real.mul_self_sqrt hd.le
  field_simp
  rw [Real.sq_sqrt hd.le]

lemma pr2_bZdotC1 (hI : 0 < dI) (a : Fin ((P2).outD 3)) :
    bZdotC P2 4 3 1 ((P2).chO 3 a) = 2 * prc ((P2).chO 3 a) := by
  rw [pr2_bZdotC dI hI (by norm_num) (pr2_opp1 dI) a, if_pos rfl, if_pos (pr2_cls_12 dI),
    pr2_bChol11 dI _ (pr2_chO_lt dI a), pr2_bChol21 dI _ (pr2_chO_lt dI a)]
  ring

lemma pr2_bZdotC2 (hI : 0 < dI) (a : Fin ((P2).outD 3)) : bZdotC P2 4 3 2 ((P2).chO 3 a) = 1 := by
  rw [pr2_bZdotC dI hI (by norm_num) (pr2_opp2 dI) a, if_pos (pr2_cls_12 dI).symm, if_pos rfl,
    pr2_bChol22 dI _ (pr2_chO_lt dI a)]
  have : bChol P2 4 ((P2).chO 3 a) 1 2 = 0 := cholRec_gt _ _ (by norm_num)
  rw [this, zero_add]

/-- **The Ż term of every output channel** of the forward use: the sum of the two inputs. -/
lemma pr2_bZdot (hI : 0 < dI) (a : Fin ((P2).outD 3)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ) :
    bZdot P2 4 3 ((P2).chO 3 a) ξ = bInp P2 4 1 ((P2).chO 3 a) ξ + bInp P2 4 2 ((P2).chO 3 a) ξ := by
  rw [(rect_zdot_coef P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num : 3 < 4) a).1 ξ,
    Fin.sum_univ_eq_sum_range (fun t => if OppUse P2 t 3 then bZdotC P2 4 3 t ((P2).chO 3 a) *
      bDir P2 4 ((P2).chO 3 a) ξ t else 0) 3]
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add]
  rw [if_neg (pr2_nopp_0 dI), if_pos (pr2_opp1 dI), if_pos (pr2_opp2 dI), pr2_bZdotC1 dI hI,
    pr2_bZdotC2 dI hI, pr2_bDir1 dI _ (pr2_chO_lt dI a), pr2_bDir2 dI _ (pr2_chO_lt dI a), pr2_bInp1]
  ring

/-! ### The class-normalised Gram, its Cholesky factor and the class coefficients -/

lemma pr2_sum_out (F : Fin ((P2).outD 3) → ℝ) : ∑ a, F a = F ⟨0, by rw [pr2_outD3]; norm_num⟩ + F ⟨1, by rw [pr2_outD3]; norm_num⟩ :=
  Fin.sum_univ_two F

lemma pr2_prc_chO0 : prc ((P2).chO 3 (⟨0, by rw [pr2_outD3]; norm_num⟩ : Fin ((P2).outD 3))) = 1 := by
  show prc 0 = 1
  simp [prc]

lemma pr2_prc_chO1 : prc ((P2).chO 3 (⟨1, by rw [pr2_outD3]; norm_num⟩ : Fin ((P2).outD 3))) = 2 := by
  show prc 1 = 2
  simp [prc]

lemma pr2_cGram_eq (t s : ℕ) : cGram P2 4 3 t s = (∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) t s) / 2 := by
  unfold cGram
  rw [show ((P2).outD 3 : ℝ) = 2 by norm_num [pr2_outD3]]
  rfl

lemma pr2_cGram11 : cGram P2 4 3 1 1 = 5 / 2 := by
  rw [pr2_cGram_eq, pr2_sum_out]
  simp only [pr2_bGram11, pr2_prc_chO0, pr2_prc_chO1]
  norm_num

lemma pr2_cGram21 : cGram P2 4 3 2 1 = 5 / 2 := by
  rw [pr2_cGram_eq, pr2_sum_out, pr2_bGram21 dI _ (pr2_chO_lt dI _), pr2_bGram21 dI _ (pr2_chO_lt dI _),
    pr2_prc_chO0, pr2_prc_chO1]
  norm_num

lemma pr2_cGram22 : cGram P2 4 3 2 2 = 7 / 2 := by
  rw [pr2_cGram_eq, pr2_sum_out, pr2_bGram22 dI _ (pr2_chO_lt dI _), pr2_bGram22 dI _ (pr2_chO_lt dI _),
    pr2_prc_chO0, pr2_prc_chO1]
  norm_num

lemma pr2_cChol11 : cChol P2 4 3 1 1 = Real.sqrt (5 / 2) := by
  unfold cChol
  rw [cholRec_diag, Fin.sum_univ_one, Fin.val_zero, if_neg (pr2_cls01 dI)]
  have := pr2_cGram11 dI
  unfold cGram at this ⊢
  rw [this, sub_zero]

lemma pr2_cChol21 : cChol P2 4 3 2 1 = Real.sqrt (5 / 2) := by
  have h11 := pr2_cChol11 dI
  have h21 := pr2_cGram21 dI
  unfold cChol at h11 ⊢
  rw [cholRec_lt_same _ _ (by norm_num : 1 < 2) (pr2_cls_12 dI), Fin.sum_univ_one, Fin.val_zero,
    if_neg (fun h => pr2_cls01 dI (h.trans (pr2_cls_12 dI).symm)), h11, sub_zero]
  have h21' : cGram P2 4 3 2 1 = 5 / 2 := h21
  rw [h21']
  exact Real.div_sqrt

lemma pr2_cChol22 : cChol P2 4 3 2 2 = 1 := by
  have h21 := pr2_cChol21 dI
  have h22 := pr2_cGram22 dI
  unfold cChol at h21 ⊢
  rw [cholRec_diag, Fin.sum_univ_two, Fin.val_zero, Fin.val_one,
    if_neg (fun h => pr2_cls01 dI (h.trans (pr2_cls_12 dI).symm)), if_pos (pr2_cls_12 dI), h21]
  have h22' : cGram P2 4 3 2 2 = 7 / 2 := h22
  rw [h22', zero_add, Real.sq_sqrt (by norm_num)]
  norm_num

/-- The normal equations of the residual against the Gaussian parts of the two transposed uses. -/
lemma pr2_Xi (hI : 0 < dI) {u : ℕ} (hu : u < 3) (huo : OppUse P2 u 3) :
    ∑ b : Fin ((P2).inD 3), ∫ ξ, bGauss P2 4 u ((P2).chI 3 b) ξ * bRes P2 4 3 ((P2).chI 3 b) ξ
        ∂(stdPi (4 * ((2 + dI) * (2 + dI))))
      = (∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 1)
        + ∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 2 := by
  have hPL := pr2_blockPL dI
  have hlab := pr2_labInj dI
  have hint : ∀ (b : Fin ((P2).inD 3)) (j : ℕ), Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ =>
      bGauss P2 4 u ((P2).chI 3 b) ξ * bGauss P2 4 j ((P2).chI 3 b) ξ) (stdPi _) :=
    fun b j => integrable_mul_plx (plx_bGauss P2 4 u _) (plx_bGauss P2 4 j _)
  have hb : ∀ b : Fin ((P2).inD 3), ∫ ξ, bGauss P2 4 u ((P2).chI 3 b) ξ * bRes P2 4 3 ((P2).chI 3 b) ξ
        ∂(stdPi (4 * ((2 + dI) * (2 + dI))))
      = ((P2).dI ((P2).mat 3) : ℝ)⁻¹ * ((∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 1)
        + ∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 2) := by
    intro b
    simp only [pr2_bRes3, mul_add]
    rw [integral_add (hint b 1) (hint b 2),
      integral_bGauss_mul P2 hPL hlab (by norm_num : 3 < 4) hu (by norm_num : 1 < 3) huo (pr2_opp1 dI) b,
      integral_bGauss_mul P2 hPL hlab (by norm_num : 3 < 4) hu (by norm_num : 2 < 3) huo (pr2_opp2 dI) b]
  rw [Finset.sum_congr rfl fun b _ => hb b, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    pr2_inD3, pr2_dI3]
  have hd : (dI : ℝ) ≠ 0 := by exact_mod_cast hI.ne'
  field_simp

lemma pr2_cZ_eq (hI : 0 < dI) {u : ℕ} (hu : u < 3) (huo : OppUse P2 u 3) (hpu : cChol P2 4 3 u u ≠ 0) :
    ∑ w : Fin 3, (if OppUse P2 w 3 then cChol P2 4 3 u w * cZdotC P2 4 3 w else 0)
      = ((∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 1)
        + ∑ a : Fin ((P2).outD 3), bGram P2 4 ((P2).chO 3 a) u 2) / 2 := by
  rw [cChol_cZdotC P2 (pr2_blockPL dI) hu huo hpu ⟨0, by rw [pr2_outD3]; norm_num⟩, pr2_Xi dI hI hu huo,
    show ((P2).outD 3 : ℝ) = 2 by norm_num [pr2_outD3]]

lemma pr2_cChol12 : cChol P2 4 3 1 2 = 0 := cholRec_gt _ _ (by norm_num)

lemma pr2_cZdotC1 (hI : 0 < dI) : cZdotC P2 4 3 1 = Real.sqrt 10 := by
  have h := pr2_cZ_eq dI hI (u := 1) (by norm_num) (pr2_opp1 dI) (by rw [pr2_cChol11]; positivity)
  rw [Fin.sum_univ_eq_sum_range (fun w => if OppUse P2 w 3 then cChol P2 4 3 1 w * cZdotC P2 4 3 w else 0) 3] at h
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] at h
  rw [if_neg (pr2_nopp_0 dI), if_pos (pr2_opp1 dI), if_pos (pr2_opp2 dI), pr2_cChol11, pr2_cChol12, zero_mul,
    add_zero, pr2_sum_out, pr2_sum_out] at h
  rw [pr2_bGram11, pr2_bGram12 dI _ (pr2_chO_lt dI _), pr2_bGram11, pr2_bGram12 dI _ (pr2_chO_lt dI _),
    pr2_prc_chO0, pr2_prc_chO1] at h
  have h5 : Real.sqrt (5 / 2) * Real.sqrt 10 = 5 := by
    rw [← Real.sqrt_mul (by norm_num), show (5 / 2 * 10 : ℝ) = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hp : Real.sqrt (5 / 2) ≠ 0 := by positivity
  apply mul_left_cancel₀ hp
  rw [h5]
  linarith

lemma pr2_cZdotC2 (hI : 0 < dI) : cZdotC P2 4 3 2 = 1 := by
  have h1 := pr2_cZdotC1 dI hI
  have h := pr2_cZ_eq dI hI (u := 2) (by norm_num) (pr2_opp2 dI) (by rw [pr2_cChol22]; norm_num)
  rw [Fin.sum_univ_eq_sum_range (fun w => if OppUse P2 w 3 then cChol P2 4 3 2 w * cZdotC P2 4 3 w else 0) 3] at h
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] at h
  rw [if_neg (pr2_nopp_0 dI), if_pos (pr2_opp1 dI), if_pos (pr2_opp2 dI), pr2_cChol21, pr2_cChol22, h1,
    pr2_sum_out, pr2_sum_out] at h
  rw [pr2_bGram21 dI _ (pr2_chO_lt dI _), pr2_bGram22 dI _ (pr2_chO_lt dI _), pr2_bGram21 dI _ (pr2_chO_lt dI _),
    pr2_bGram22 dI _ (pr2_chO_lt dI _), pr2_prc_chO0, pr2_prc_chO1] at h
  have h5 : Real.sqrt (5 / 2) * Real.sqrt 10 = 5 := by
    rw [← Real.sqrt_mul (by norm_num), show (5 / 2 * 10 : ℝ) = 5 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  linarith

/-- The observable: the limit of channel a of the forward output is twice the profile. -/
lemma pr2_limit (hI : 0 < dI) (a : Fin ((P2).outD 3)) :
    blockLimit P2 4 (fun r => r 3 ((P2).chO 3 a)) = 2 * prc a := by
  have hb := pr2_chO_lt dI a
  have e : ∀ ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ, bZdot P2 4 3 ((P2).chO 3 a) ξ
      = prc ((P2).chO 3 a) + (pr2Row dI ξ 0 ((P2).chO 3 a) + prc ((P2).chO 3 a)) := fun ξ => by
    rw [pr2_bZdot dI hI a ξ, pr2_bInp1, pr2_bInp2]
  have hint : Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ =>
      prc ((P2).chO 3 a) + (pr2Row dI ξ 0 ((P2).chO 3 a) + prc ((P2).chO 3 a))) (stdPi _) :=
    (integrable_const _).add ((pr2_g_integrable dI _ hb).add (integrable_const _))
  have hl := blockLimit_gen P2 (pr2_blockPL dI) (pr2_labInj dI) (by norm_num : 3 < 4) (pr2_first3 dI) a
    (by simpa only [e] using hint)
  refine hl.trans ?_
  have hg : Integrable (fun ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ =>
      pr2Row dI ξ 0 ((P2).chO 3 a) + prc ((P2).chO 3 a)) (stdPi _) :=
    (pr2_g_integrable dI _ hb).add (integrable_const _)
  simp only [e]
  rw [integral_add (integrable_const _) hg, integral_add (pr2_g_integrable dI _ hb) (integrable_const _),
    pr2_g_mean dI _ hb]
  simp
  ring

/-- **The recursion across two correlated opposite uses** (`pr2Spec`). Class Gram [[5/2, 5/2], [5/2, 7/2]], Cholesky
    [[√(5/2), 0], [√(5/2), 1]], coefficients (√10, 1); the Ż term of channel a is ỹ_1(a) + ỹ_2(a) = 2 c_a + g_a and
    the limit of channel a of the forward output is 2 c_a. -/
theorem rect_zdot_two_uses (hI : 0 < dI) :
    BlockPL (pr2Spec dI) ∧ BlockMomentFree (pr2Spec dI) ∧ LabInj (pr2Spec dI) ∧ (pr2Spec dI).outD 3 = 2 ∧
    cChol (pr2Spec dI) 4 3 1 1 = Real.sqrt (5 / 2) ∧ cChol (pr2Spec dI) 4 3 2 1 = Real.sqrt (5 / 2) ∧
    cChol (pr2Spec dI) 4 3 2 2 = 1 ∧ cZdotC (pr2Spec dI) 4 3 1 = Real.sqrt 10 ∧ cZdotC (pr2Spec dI) 4 3 2 = 1 ∧
    (∀ (a : Fin ((pr2Spec dI).outD 3)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ),
      bZdot (pr2Spec dI) 4 3 ((pr2Spec dI).chO 3 a) ξ
        = bInp (pr2Spec dI) 4 1 ((pr2Spec dI).chO 3 a) ξ + bInp (pr2Spec dI) 4 2 ((pr2Spec dI).chO 3 a) ξ) ∧
    ∀ a : Fin ((pr2Spec dI).outD 3),
      blockLimit (pr2Spec dI) 4 (fun r => r 3 ((pr2Spec dI).chO 3 a)) = 2 * prc a :=
  ⟨pr2_blockPL dI, pr2_momentFree dI, pr2_labInj dI, pr2_outD3 dI, pr2_cChol11 dI, pr2_cChol21 dI,
    pr2_cChol22 dI, pr2_cZdotC1 dI hI, pr2_cZdotC2 dI hI, fun a ξ => pr2_bZdot dI hI a ξ, pr2_limit dI hI⟩

end Two

end TensorEngine.Blocks
