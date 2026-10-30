/- Rectangular-class Ż: the rows of a use that is the first of its class. Without an earlier use of its class the
   pivot of each pair is the root of its Gram diagonal (`pg_first_pair`), padding pairs are zero (`eGauss_pad`), and with
   no earlier opposite use either the row is Gaussian (`asmRow_gauss`); otherwise it is the Gaussian part plus the Ż
   term and the limit of the output is the mean of that term (`asmRow_gen`, `blockLimit_gen`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Gauss
import TensorEngine.Proofs.Blocks.RectZdot.Factor

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-! ### First pairs of a class and padding pairs -/

/-- Use 0 has no earlier use. -/
lemma first_zero : ∀ s < 0, cls S.mat S.tr s ≠ cls S.mat S.tr 0 := fun s hs => absurd hs (Nat.not_lt_zero s)

lemma nopp_zero : ∀ s < 0, ¬ OppUse S s 0 := fun s hs => absurd hs (Nat.not_lt_zero s)

/-- A pair outside the block sizes has the zero input. -/
lemma inpM_pad (k : ℕ) (a b : Fin D) (hp : ¬ ((a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k)) {N : ℕ}
    (θ : GenX.ParG N) (u : Fin N → ℝ) : inpM (eσ S) (eφ S) θ N (eIdx k a b) u = 0 := by
  unfold inpM
  split_ifs with h
  · have h0 : eφ S (eIdx k a b) (fun c => GenX.pg θ 4 c c) (fun c => u (Fin.castLE h c)) = 0 :=
      (eφ_block S k a b _ _).trans (ite_eq_right hp)
    rw [h0, mul_zero]
  · rfl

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
        · rw [ite_eq_left ht, ih t t.isLt, mul_zero]
        · rw [ite_eq_right ht]
    · exact cholRec_lt_ne c Γ hu hm
  · rw [cholRec_diag, h, Finset.sum_eq_zero fun t _ => ?_]
    · simp
    · by_cases ht : c t = c u
      · rw [ite_eq_left ht, ih t t.isLt]
        simp
      · rw [ite_eq_right ht]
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

/-- No earlier pair shares the class of (k; a, b) when no earlier use shares the class of k. -/
lemma not_cls_of_lt (hlab : LabInj S) {k : ℕ} (a b : Fin D)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) {t : ℕ} (ht : t < eIdx k a b) :
    cls (eMat S) (eTr S) t ≠ cls (eMat S) (eTr S) (eIdx k a b) := by
  intro h
  obtain ⟨s, rfl⟩ := exists_of_cls_eIdx S hlab a b k t h
  have hcs := (cls_eIdx_eq_iff S hlab a b s k).1 h
  rcases lt_trichotomy s k with hs | rfl | hs
  · exact hfirst s hs hcs
  · exact lt_irrefl _ ht
  · exact absurd ht (not_lt.2 (eIdx_lt_eIdx_of_lt hs _ _ _ _).le)

/-- The Gaussian part of the first pair of its class is its pivot times its own coordinate. -/
lemma eGauss_first (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a b : Fin D)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (ξ : Fin (K * (D * D)) → ℝ) :
    eGauss S K (eIdx k a b) ξ
      = GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b) * rd ξ (eIdx k a b) := by
  rw [eGauss_eq S (eIdx_lt hk a b) ξ, Finset.sum_eq_zero fun t _ => ite_eq_right (not_cls_of_lt S hlab a b hfirst t.isLt),
    zero_add]
  rfl

/-- The pivot of the first pair of its class is the root of its Gram diagonal. -/
lemma pg_diag_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a b : Fin D)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) :
    GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b)
      = Real.sqrt (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b)) := by
  rw [pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) (jointPL_eφ S hPL) (eIdx_lt hk a b) le_rfl, cholRec_diag,
    Finset.sum_eq_zero fun t _ => ite_eq_right (not_cls_of_lt S hlab a b hfirst t.isLt), sub_zero]

/-- The Ż coefficient read at the horizon. -/
lemma eZdotC_eq_pg {K e t : ℕ} (he : e < K * (D * D)) (ht : t < e) :
    eZdotC S K e t = GenX.pg (rθ S K) 2 e t :=
  (pg_thetaStarGM_stage (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (Nat.succ_le_of_lt he) 2 (Nat.lt_succ_self e)
    (ht.trans (Nat.lt_succ_self e))).symm


/-! ### Rows and limit of a first use of its class -/

/-- The row of a pair of a use with no earlier opposite use is its Gaussian part. -/
lemma zG_eq_eGauss (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hnopp : ∀ s < k, ¬ OppUse S s k) (a b : Fin D) (ξ : Fin (K * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (eIdx k a b) = eGauss S K (eIdx k a b) ξ := by
  have he := eIdx_lt hk a b
  rw [rd, dite_eq_left he, zG_eq S hPL he ξ, Finset.sum_eq_zero, add_zero]
  intro t _
  rw [ite_eq_right]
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
    · rw [ite_eq_left hc]
    · rw [ite_eq_right hc]
      exact eGauss_pad S hPL hk b c (fun h => hc h.2) ξ
  rw [Finset.sum_congr rfl fun c _ => h1 c,
    sum_fin_pad (S.inD k) (S.inD_le k) fun c => eGauss S K (eIdx k b c) ξ]

/-- The pivot of a pair of a first use of its class: the root of its Gram diagonal over √(dI w), 0 on padding pairs. -/
lemma pg_first_pair (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (a b : Fin D) :
    GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b)
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then (Real.sqrt (S.dI (S.mat k)))⁻¹ * bChol S K b k k else 0 := by
  rw [pg_diag_first S hPL hlab hk a b hfirst]
  by_cases hr : (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k
  · rw [ite_eq_left hr, gram_pair S hk hk rfl a b hr.1 hr.2]
    have hc : bChol S K b k k = Real.sqrt (bGram S K b k k) := by
      unfold bChol
      rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin k) _ => ite_eq_right (hfirst t t.isLt), sub_zero]
    rw [hc, Real.sqrt_div' _ (Nat.cast_nonneg _), div_eq_inv_mul]
  · rw [ite_eq_right hr]
    have : GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b) = 0 := by
      simp [GenX.gramG, inpM_pad S k a b hr]
    rw [this, Real.sqrt_zero]

/-- The row at a pair of a first use of its class, with no earlier opposite use, is its pivot times its coordinate. -/
lemma zG_first_pair (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (hnopp : ∀ s < k, ¬ OppUse S s k) (a b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) ξ) (eIdx k a b)
      = (if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then (Real.sqrt (S.dI (S.mat k)))⁻¹ * bChol S K b k k else 0)
        * rd ξ (eIdx k a b) := by
  rw [zG_eq_eGauss S hPL hlab hk hnopp a b ξ, eGauss_first S hlab hk a b hfirst ξ,
    pg_first_pair S hPL hlab hk hfirst a b]

lemma bRes_first {K k : ℕ} (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) : bRes S K k b ξ = bInp S K k b ξ := by
  unfold bRes
  rw [Finset.sum_eq_zero, sub_zero]
  intro s _
  rw [ite_eq_right (hfirst s s.isLt)]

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
  · rw [ite_eq_left hb]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases hc : cls (eMat S) (eTr S) t = oppClass (eMat S) (eTr S) (eIdx k (S.chO k a) b)
    · rw [ite_eq_left hc, ite_eq_left hc, cxU_eq (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (jointPL_eφ S hPL) he t.isLt hc,
        Finset.sum_eq_zero fun s _ => ite_eq_right (not_cls_of_lt S hlab (S.chO k a) b hfirst s.isLt), add_zero,
        eZdotC_eq_pg S he t.isLt]
    · rw [ite_eq_right hc, ite_eq_right hc]
  · rw [ite_eq_right hb]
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
    rw [rd, dite_eq_left he, zG_eq S hPL he ξ, ← zdot_part_gen S hPL hlab hk hfirst a b ξ]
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
  rw [integral_add (integrable_finsetSum _ fun b _ => (integrable_rd _ _).const_mul _) hint,
    integral_finsetSum _ fun b _ => (integrable_rd _ _).const_mul _]
  simp [integral_const_mul, integral_rd]

end TensorEngine.Blocks
