/- Rectangular-class Ż: non-exchangeable channels. The program of `TwoUse` (the matrix transposed on a deterministic
   channel profile cp, then forward on its output) has, at every channel, the per-channel pivot cp, the pair
   coefficient cp / dI, the block coefficient bZdotC = cp, the direction 1 and so the Ż term cp; the class-normalised
   pivot is the root of the mean square profile and equals the class coefficient; the limit of the forward output at
   channel a is cp(a) (the Gaussian parts are centred). The channel profile c = (1, 2) of `prSpec` is the instance
   (`rect_zdot_profile`). -/
import TensorEngine.Proofs.Blocks.RectZdot.Coef
import TensorEngine.Proofs.Blocks.RectZdot.Factor
import TensorEngine.Proofs.Blocks.RectZdot.Ray

set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

/-! ### Gaussian coordinates -/

lemma continuous_rd {N : ℕ} (e : ℕ) : Continuous fun ξ : Fin N → ℝ => rd ξ e := by
  unfold rd
  by_cases h : e < N
  · simp only [dif_pos h]
    exact continuous_apply _
  · simp only [dif_neg h]
    exact continuous_const

lemma abs_rd_le {N : ℕ} (ξ : Fin N → ℝ) (e : ℕ) : |rd ξ e| ≤ 1 + ‖ξ‖ := by
  have h := norm_rd_sub_le ξ 0 e
  have h0 : rd (0 : Fin N → ℝ) e = 0 := by
    unfold rd
    split_ifs <;> rfl
  rw [h0, sub_zero, sub_zero] at h
  linarith [norm_nonneg ξ]

lemma integrable_rd (N e : ℕ) : Integrable (fun ξ : Fin N → ℝ => rd ξ e) (stdPi N) :=
  integrable_stdPi_of_growth (continuous_rd e).aestronglyMeasurable (C := 1) (r := 1) fun ξ => by
    rw [one_mul, pow_one]
    exact abs_rd_le ξ e

lemma integrable_rd_mul (N e e' : ℕ) : Integrable (fun ξ : Fin N → ℝ => rd ξ e * rd ξ e') (stdPi N) :=
  integrable_stdPi_of_growth ((continuous_rd e).mul (continuous_rd e')).aestronglyMeasurable (C := 1) (r := 2)
    fun ξ => by
      rw [abs_mul, one_mul]
      calc |rd ξ e| * |rd ξ e'| ≤ (1 + ‖ξ‖) * (1 + ‖ξ‖) :=
            mul_le_mul (abs_rd_le ξ e) (abs_rd_le ξ e') (abs_nonneg _) (by positivity)
        _ = (1 + ‖ξ‖) ^ 2 := by ring

lemma integral_coord {N : ℕ} (j : Fin N) {f : ℝ → ℝ} (hf : Measurable f) :
    ∫ ξ : Fin N → ℝ, f (ξ j) ∂(stdPi N) = ∫ x, f x ∂(gaussianReal 0 1) := by
  have h := measurePreserving_eval (fun _ : Fin N => gaussianReal 0 1) j
  conv_rhs => rw [← h.map_eq]
  rw [integral_map (measurable_pi_apply j).aemeasurable hf.aestronglyMeasurable]
  rfl

lemma integral_sq_gaussian : ∫ x : ℝ, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  have h := variance_eq_sub (memLp_id_gaussianReal' (μ := 0) (v := 1) 2 (by simp))
  simp only [variance_id_gaussianReal, id, integral_id_gaussianReal] at h
  have h' : ∫ x : ℝ, x ^ 2 ∂(gaussianReal 0 1) = ((gaussianReal 0 1)[(fun x : ℝ => x) ^ 2]) := by
    simp [Pi.pow_apply]
  rw [h']
  simp at h
  linarith

lemma integral_rd (N e : ℕ) : ∫ ξ : Fin N → ℝ, rd ξ e ∂(stdPi N) = 0 := by
  by_cases he : e < N
  · have h : ∀ ξ : Fin N → ℝ, rd ξ e = ξ ⟨e, he⟩ := fun ξ => by simp [rd, he]
    simp_rw [h]
    simpa [integral_id_gaussianReal] using integral_coord (N := N) ⟨e, he⟩ (f := fun x => x) measurable_id
  · simp [rd, he]

/-- The coordinates of the Gaussian row are orthonormal. -/
lemma integral_rd_mul_rd (N e e' : ℕ) :
    ∫ ξ : Fin N → ℝ, rd ξ e * rd ξ e' ∂(stdPi N) = if e = e' ∧ e < N then 1 else 0 := by
  by_cases he : e < N
  · by_cases he' : e' < N
    · by_cases hee : e = e'
      · subst hee
        have h : ∀ ξ : Fin N → ℝ, rd ξ e * rd ξ e = ξ ⟨e, he⟩ ^ 2 := fun ξ => by
          simp [rd, he, sq]
        simp_rw [h]
        rw [if_pos ⟨trivial, he⟩, integral_coord (N := N) ⟨e, he⟩ (f := fun x => x ^ 2) (by fun_prop),
          integral_sq_gaussian]
      · rw [if_neg (fun h => hee h.1)]
        refine integral_rd_mul_eq_zero_of_update e (F := fun ξ => rd ξ e') (L := 1) (p := 0)
          (fun v v' => by simpa using norm_rd_sub_le v v' e') fun ξ x => ?_
        unfold rd updAt
        have : e' ≠ e := fun h => hee h.symm
        simp [this]
    · have : ∀ ξ : Fin N → ℝ, rd ξ e' = 0 := fun ξ => by simp [rd, he']
      simp only [this, mul_zero, integral_zero]
      rw [if_neg]
      rintro ⟨rfl, -⟩
      exact he' he
  · have : ∀ ξ : Fin N → ℝ, rd ξ e = 0 := fun ξ => by simp [rd, he]
    simp [this, he]

/-- The pairing of two linear combinations of distinct coordinates. -/
lemma integral_lin_mul_lin {N : ℕ} {ι : Type*} (s : Finset ι) (u w : ι → ℝ) (e : ι → ℕ)
    (hinj : Set.InjOn e s) (hlt : ∀ i ∈ s, e i < N) :
    ∫ ξ : Fin N → ℝ, (∑ i ∈ s, u i * rd ξ (e i)) * ∑ j ∈ s, w j * rd ξ (e j) ∂(stdPi N)
      = ∑ i ∈ s, u i * w i := by
  simp_rw [Finset.sum_mul]
  rw [integral_finset_sum _ fun i _ => ?_]
  · refine Finset.sum_congr rfl fun i hi => ?_
    simp_rw [Finset.mul_sum]
    rw [integral_finset_sum _ fun j _ => ?_]
    · have hij : ∀ j ∈ s, ∫ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) ∂(stdPi N)
          = u i * w j * (if e i = e j then 1 else 0) := by
        intro j hj
        have h : ∀ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) = (u i * w j) * (rd ξ (e i) * rd ξ (e j)) :=
          fun ξ => by ring
        simp_rw [h]
        rw [integral_const_mul, integral_rd_mul_rd]
        by_cases hh : e i = e j
        · rw [if_pos hh, if_pos ⟨hh, hlt i hi⟩, mul_one]
        · rw [if_neg hh, if_neg (fun h => hh h.1), mul_zero]
      rw [Finset.sum_congr rfl hij, Finset.sum_eq_single_of_mem i hi]
      · simp
      · intro j hj hji
        rw [if_neg (fun h => hji (hinj hj hi h.symm)), mul_zero]
    · have h : ∀ ξ : Fin N → ℝ, u i * rd ξ (e i) * (w j * rd ξ (e j)) = (u i * w j) * (rd ξ (e i) * rd ξ (e j)) :=
        fun ξ => by ring
      simp_rw [h]
      exact (integrable_rd_mul N _ _).const_mul _
  · have h : ∀ ξ : Fin N → ℝ, (u i * rd ξ (e i)) * ∑ j ∈ s, w j * rd ξ (e j)
        = ∑ j ∈ s, (u i * w j) * (rd ξ (e i) * rd ξ (e j)) := fun ξ => by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp_rw [h]
    exact integrable_finset_sum _ fun j _ => (integrable_rd_mul N _ _).const_mul _

/-- The pairing of one coordinate with a linear combination of distinct coordinates. -/
lemma integral_rd_mul_lin {N : ℕ} {ι : Type*} (s : Finset ι) (w : ι → ℝ) (e : ι → ℕ) (i0 : ι) (hi0 : i0 ∈ s)
    (hinj : Set.InjOn e s) (hlt : ∀ i ∈ s, e i < N) :
    ∫ ξ : Fin N → ℝ, rd ξ (e i0) * ∑ j ∈ s, w j * rd ξ (e j) ∂(stdPi N) = w i0 := by
  classical
  have h := integral_lin_mul_lin (N := N) s (fun i => if i = i0 then 1 else 0) w e hinj hlt
  simpa [ite_mul, Finset.sum_ite_eq', hi0] using h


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
      (eφ_block S k a b _ _).trans (if_neg hp)
    rw [h0, mul_zero]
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
  rw [eGauss_eq S (eIdx_lt hk a b) ξ, Finset.sum_eq_zero fun t _ => if_neg (not_cls_of_lt S hlab a b hfirst t.isLt),
    zero_add]
  rfl

/-- The pivot of the first pair of its class is the root of its Gram diagonal. -/
lemma pg_diag_first (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a b : Fin D)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) :
    GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b)
      = Real.sqrt (GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b)) := by
  rw [pg_star_chol (eMat S) (eTr S) (eσ S) (eψ S) (jointPL_eφ S hPL) (eIdx_lt hk a b) le_rfl, cholRec_diag,
    Finset.sum_eq_zero fun t _ => if_neg (not_cls_of_lt S hlab a b hfirst t.isLt), sub_zero]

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

/-- The pivot of a pair of a first use of its class: the root of its Gram diagonal over √(dI w), 0 on padding pairs. -/
lemma pg_first_pair (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (a b : Fin D) :
    GenX.pg (rθ S K) 0 (eIdx k a b) (eIdx k a b)
      = if (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k then (Real.sqrt (S.dI (S.mat k)))⁻¹ * bChol S K b k k else 0 := by
  rw [pg_diag_first S hPL hlab hk a b hfirst]
  by_cases hr : (a : ℕ) < S.outD k ∧ (b : ℕ) < S.inD k
  · rw [if_pos hr, gram_pair S hk hk rfl a b hr.1 hr.2]
    have hc : bChol S K b k k = Real.sqrt (bGram S K b k k) := by
      unfold bChol
      rw [cholRec_diag, Finset.sum_eq_zero fun (t : Fin k) _ => if_neg (hfirst t t.isLt), sub_zero]
    rw [hc, Real.sqrt_div' _ (Nat.cast_nonneg _), div_eq_inv_mul]
  · rw [if_neg hr]
    have : GenX.gramG (eMat S) (eTr S) (eσ S) (eφ S) (K * (D * D)) (rθ S K) (eIdx k a b) (eIdx k a b) = 0 := by
      simp [GenX.gramG, inpM_pad S k a b hr]
    rw [this, Real.sqrt_zero]

lemma bRes_first {K k : ℕ} (hfirst : ∀ s < k, cls S.mat S.tr s ≠ cls S.mat S.tr k) (b : Fin D)
    (ξ : Fin (K * (D * D)) → ℝ) : bRes S K k b ξ = bInp S K k b ξ := by
  unfold bRes
  rw [Finset.sum_eq_zero, sub_zero]
  intro s _
  rw [if_neg (hfirst s s.isLt)]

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


/-! ### One transposed use on a channel profile, then the forward use on its output -/

/-- Use 0 is the transpose of the matrix on the deterministic channel profile cp; use 1 is the matrix forward on the
    channels of vector 0. -/
structure TwoUse (cp : ℕ → ℝ) : Prop where
  mat : ∀ k, S.mat k = S.mat 0
  tr0 : S.tr 0 = true
  tr1 : S.tr 1 = false
  σ0 : S.σ 0 = 1
  σ1 : S.σ 1 = 1
  Φ0 : ∀ m u (b : Fin D), S.Φ 0 m u b = cp b
  Φ1 : ∀ m (u : Fin 1 → Fin D → ℝ) (b : Fin D), S.Φ 1 m u b = u 0 b
  nonneg : ∀ b, 0 ≤ cp b

namespace TwoUse

variable {S} {cp : ℕ → ℝ} (hu : TwoUse S cp)
include hu

lemma outD0 : S.outD 0 = S.dI (S.mat 0) := by simp [Spec.outD, hu.tr0]

lemma inD0 : S.inD 0 = S.dO (S.mat 0) := by simp [Spec.inD, hu.tr0]

lemma outD1 : S.outD 1 = S.dO (S.mat 0) := by simp [Spec.outD, hu.tr1, hu.mat 1]

lemma inD1 : S.inD 1 = S.dI (S.mat 0) := by simp [Spec.inD, hu.tr1, hu.mat 1]

lemma opp : OppUse S 0 1 := by
  show cls S.mat S.tr 0 = oppClass S.mat S.tr 1
  rw [cls_eq_opp_iff]
  exact ⟨(hu.mat 1).symm, by simp [hu.tr0, hu.tr1]⟩

lemma first1 : ∀ s < 1, cls S.mat S.tr s ≠ cls S.mat S.tr 1 := by
  intro s hs h
  obtain rfl : s = 0 := by omega
  have := ((cls_eq_iff S.mat S.tr).1 h).2
  simp [hu.tr0, hu.tr1] at this

lemma bInp0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bInp S 2 0 b ξ = cp b := by
  unfold bInp
  rw [hu.σ0, hu.Φ0, one_mul]

lemma bInp1 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = asmRow D (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) 0 b := by
  unfold bInp
  rw [hu.σ1, hu.Φ1, one_mul]
  rfl

lemma bGram0 (b : Fin D) : bGram S 2 b 0 0 = cp b * cp b := by
  simp [bGram, hu.bInp0]

lemma bChol0 (b : Fin D) : bChol S 2 b 0 0 = cp b := by
  unfold bChol
  rw [cholRec_diag]
  simp [hu.bGram0, Real.sqrt_mul_self (hu.nonneg b)]

lemma bDir0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) : bDir S 2 b ξ 0 = (cp b)⁻¹ * cp b := by
  rw [bDir]
  simp [hu.bChol0, hu.bInp0]

/-- The pivot of a pair of use 0. -/
lemma pg0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) :
    GenX.pg (rθ S 2) 0 (eIdx 0 a b) (eIdx 0 a b)
      = if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then cp b / Real.sqrt (S.dI (S.mat 0)) else 0 := by
  rw [pg_first_pair S hPL hlab (by norm_num) (first_zero S) a b, hu.bChol0]
  split_ifs <;> ring

/-- The rows of use 0 are Gaussian. -/
lemma zG0 (hPL : BlockPL S) (hlab : LabInj S) (a b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    rd (GenX.zG (eMat S) (eTr S) (eσ S) (eφ S) (2 * (D * D)) (rθ S 2) ξ) (eIdx 0 a b)
      = (if (a : ℕ) < S.outD 0 ∧ (b : ℕ) < S.inD 0 then cp b / Real.sqrt (S.dI (S.mat 0)) else 0)
        * rd ξ (eIdx 0 a b) := by
  rw [zG_eq_eGauss S hPL hlab (by norm_num) (nopp_zero S) a b ξ, eGauss_first S hlab (by norm_num) a b (first_zero S) ξ,
    hu.pg0 hPL hlab]

/-- The input of use 1 at channel b: the Gaussian rows of use 0, weighted by the profile. -/
lemma bInp1_eq (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = ∑ c : Fin D, (if (b : ℕ) < S.outD 0 ∧ (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0))
      else 0) * rd ξ (eIdx 0 b c) := by
  rw [hu.bInp1]
  exact Finset.sum_congr rfl fun c _ => hu.zG0 hPL hlab b c ξ

/-- For an output channel of use 0, the input of use 1 is the Gaussian part of use 0 over its input channels. -/
lemma bInp1_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bInp S 2 1 b ξ = ∑ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  rw [hu.bInp1_eq hPL hlab]
  have : ∀ c : Fin D, (if (b : ℕ) < S.outD 0 ∧ (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0)) else 0)
      * rd ξ (eIdx 0 b c)
      = if (c : ℕ) < S.inD 0 then cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b c) else 0 := by
    intro c
    by_cases hc : (c : ℕ) < S.inD 0
    · simp [hb, hc]
    · simp [hc]
  rw [Finset.sum_congr rfl fun c _ => this c,
    sum_fin_pad (S.inD 0) (S.inD_le 0) fun c => cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b c)]
  rfl

lemma bGauss0 (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) :
    bGauss S 2 0 b ξ = ∑ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 b (S.chI 0 c)) := by
  unfold bGauss
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [eGauss_first S hlab (by norm_num) b (S.chI 0 c) (first_zero S), hu.pg0 hPL hlab, if_pos ⟨hb, c.isLt⟩]
  rfl


/-- The projection of the channel residual of use 1 on the Gaussian of the pair of use 0 at the same channels. -/
lemma bProj1 (hPL : BlockPL S) (hlab : LabInj S) (a : Fin (S.outD 1)) (b : Fin (S.inD 1)) :
    bProj S 2 1 0 (S.chO 1 a) (S.chI 1 b) = cp a / Real.sqrt (S.dI (S.mat 0)) := by
  have hb : ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := by
    rw [hu.outD0, ← hu.inD1]
    exact b.isLt
  have ha : (a : ℕ) < S.inD 0 := by
    rw [hu.inD0, ← hu.outD1]
    exact a.isLt
  have hc : S.chO 1 a = S.chI 0 ⟨a, ha⟩ := Fin.ext rfl
  unfold bProj
  have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, rd ξ (eIdx 0 (S.chI 1 b) (S.chO 1 a)) * bRes S 2 1 (S.chI 1 b) ξ
      = rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 ⟨a, ha⟩)) * ∑ c : Fin (S.inD 0),
        cp c / Real.sqrt (S.dI (S.mat 0)) * rd ξ (eIdx 0 (S.chI 1 b) (S.chI 0 c)) := fun ξ => by
    rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab _ hb, hc]
  simp_rw [h1]
  exact integral_rd_mul_lin (N := 2 * (D * D)) Finset.univ (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0)))
    (fun c => eIdx 0 (S.chI 1 b) (S.chI 0 c)) ⟨a, ha⟩ (Finset.mem_univ _)
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)

lemma bZdotC1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1)) :
    bZdotC S 2 1 0 (S.chO 1 a) = cp a := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).2 0 (by norm_num) hu.opp]
  simp only [hu.bProj1 hPL hlab a, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hs := Real.sq_sqrt hd'.le
  have hp : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  rw [hu.inD1, hu.mat 1]
  field_simp
  rw [hs]
  ring

/-- The Ż term of channel a of use 1 is the profile. -/
lemma bZdot1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1))
    (ξ : Fin (2 * (D * D)) → ℝ) : bZdot S 2 1 (S.chO 1 a) ξ = cp a := by
  rw [(rect_zdot_coef S hPL hlab (by norm_num : 1 < 2) a).1 ξ, Fin.sum_univ_one]
  show (if OppUse S 0 1 then bZdotC S 2 1 0 (S.chO 1 a) * bDir S 2 (S.chO 1 a) ξ 0 else 0) = _
  have e : ((S.chO 1 a : Fin D) : ℕ) = (a : ℕ) := rfl
  rw [if_pos hu.opp, hu.bZdotC1 hPL hlab hd, hu.bDir0, e]
  by_cases h : cp a = 0
  · simp [h]
  · field_simp


/-! ### The class-normalised quantities -/

lemma cGram0 : cGram S 2 1 0 0 = (∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.outD 1 := by
  rw [← Fin.sum_univ_eq_sum_range (fun a => cp a * cp a) (S.outD 1)]
  simp [cGram, hu.bInp0]

lemma cChol0 : cChol S 2 1 0 0 = Real.sqrt ((∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.outD 1) := by
  unfold cChol
  rw [cholRec_diag]
  simp [hu.cGram0]

omit hu in
lemma cXi0 (b : Fin D) (ξ : Fin (2 * (D * D)) → ℝ) :
    cXi S 2 1 b ξ 0 = (cChol S 2 1 0 0)⁻¹
      * (Real.sqrt (S.dI (S.mat 1)) / Real.sqrt (S.outD 1) * bGauss S 2 0 b ξ) := by
  rw [cXi]
  simp

lemma bRes_gauss (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0)
    (ξ : Fin (2 * (D * D)) → ℝ) : bRes S 2 1 b ξ = bGauss S 2 0 b ξ := by
  rw [bRes_first S hu.first1, hu.bInp1_gauss hPL hlab b hb, hu.bGauss0 hPL hlab b hb]

lemma integral_bGauss_sq (hPL : BlockPL S) (hlab : LabInj S) (b : Fin D) (hb : (b : ℕ) < S.outD 0) :
    ∫ ξ, bGauss S 2 0 b ξ * bGauss S 2 0 b ξ ∂(stdPi (2 * (D * D)))
      = (∑ a ∈ Finset.range (S.outD 1), cp a * cp a) / S.dI (S.mat 0) := by
  simp_rw [hu.bGauss0 hPL hlab b hb]
  rw [integral_lin_mul_lin (N := 2 * (D * D)) Finset.univ (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0)))
    (fun c : Fin (S.inD 0) => cp c / Real.sqrt (S.dI (S.mat 0))) (fun c => eIdx 0 b (S.chI 0 c))
    (fun c _ c' _ h => Fin.ext (Fin.ext_iff.1 (Fin.castLE_injective _ (eIdx_injective h).2.2)))
    (fun c _ => eIdx_lt (by norm_num) _ _)]
  have hd : 0 ≤ (S.dI (S.mat 0) : ℝ) := Nat.cast_nonneg _
  have h1 : ∀ c : Fin (S.inD 0), cp c / Real.sqrt (S.dI (S.mat 0)) * (cp c / Real.sqrt (S.dI (S.mat 0)))
      = cp c * cp c / S.dI (S.mat 0) := fun c => by
    rw [div_mul_div_comm, Real.mul_self_sqrt hd]
  simp_rw [h1, ← Finset.sum_div]
  rw [Fin.sum_univ_eq_sum_range (fun a => cp a * cp a) (S.inD 0), hu.inD0, ← hu.outD1]


lemma cZdotC0 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (hO : 0 < S.outD 1)
    (hC : cChol S 2 1 0 0 ≠ 0) : cZdotC S 2 1 0 = cChol S 2 1 0 0 := by
  have hb : ∀ b : Fin (S.inD 1), ((S.chI 1 b : Fin D) : ℕ) < S.outD 0 := fun b => by
    rw [hu.outD0, ← hu.inD1]
    exact b.isLt
  set Q := ∑ a ∈ Finset.range (S.outD 1), cp a * cp a with hQ
  set C := cChol S 2 1 0 0 with hCdef
  have hterm : ∀ b : Fin (S.inD 1),
      ∫ ξ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ ∂(stdPi (2 * (D * D)))
        = C⁻¹ * (Real.sqrt (S.dI (S.mat 0)) / Real.sqrt (S.outD 1) * (Q / S.dI (S.mat 0))) := by
    intro b
    have h1 : ∀ ξ : Fin (2 * (D * D)) → ℝ, cXi S 2 1 (S.chI 1 b) ξ 0 * bRes S 2 1 (S.chI 1 b) ξ
        = (C⁻¹ * (Real.sqrt (S.dI (S.mat 0)) / Real.sqrt (S.outD 1)))
          * (bGauss S 2 0 (S.chI 1 b) ξ * bGauss S 2 0 (S.chI 1 b) ξ) := fun ξ => by
      rw [cXi0, hu.bRes_gauss hPL hlab _ (hb b), hu.mat 1]
      ring
    simp_rw [h1]
    rw [integral_const_mul, hu.integral_bGauss_sq hPL hlab _ (hb b)]
    ring
  unfold cZdotC
  rw [Finset.sum_congr rfl fun b _ => hterm b, hu.mat 1]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hd' : (0 : ℝ) < S.dI (S.mat 0) := by exact_mod_cast hd
  have hO' : (0 : ℝ) < S.outD 1 := by exact_mod_cast hO
  have hQ0 : 0 ≤ Q / S.outD 1 :=
    div_nonneg (Finset.sum_nonneg fun a _ => mul_self_nonneg _) hO'.le
  have hCC : C ^ 2 = Q / S.outD 1 := by
    rw [hCdef, hu.cChol0]
    exact Real.sq_sqrt hQ0
  have hQC : Q = C ^ 2 * S.outD 1 := by
    rw [hCC]
    field_simp
  have hsI := Real.mul_self_sqrt hd'.le
  have hsO := Real.mul_self_sqrt hO'.le
  have hpI : 0 < Real.sqrt (S.dI (S.mat 0)) := Real.sqrt_pos.2 hd'
  have hpO : 0 < Real.sqrt (S.outD 1) := Real.sqrt_pos.2 hO'
  rw [hu.inD1, hQC]
  field_simp
  exact (Real.sq_sqrt hO'.le).symm


/-! ### The observable -/

/-- **The observable.** The limit of channel a of the forward output is the Ż term (the Gaussian parts are centred). -/
lemma blockLimit1 (hPL : BlockPL S) (hlab : LabInj S) (hd : 0 < S.dI (S.mat 0)) (a : Fin (S.outD 1)) :
    blockLimit S 2 (fun r => r 1 (S.chO 1 a)) = cp a := by
  have hz := hu.bZdot1 hPL hlab hd a
  refine (blockLimit_gen S hPL hlab (by norm_num : 1 < 2) hu.first1 a ?_).trans ?_
  · simp only [hz]
    exact integrable_const _
  · simp [hz]

end TwoUse

/-! ### The channel-profile witness -/

lemma prc_nonneg (b : ℕ) : 0 ≤ prc b := by
  unfold prc
  split_ifs <;> norm_num

lemma prSpec_blockPL (dI : ℕ) : BlockPL (prSpec dI) := by
  intro k
  refine ⟨fun b => ?_, PLx.const 0⟩
  show PLx (fun v : Fin (k + k * (2 + dI)) → ℝ => if k = 0 then prc b else rdc (viewB v) 0 b)
  by_cases h : k = 0
  · simp only [h, if_true]
    exact PLx.const _
  · simp only [h, if_false]
    exact plx_rdc _ _ _ _

lemma prSpec_labInj (dI : ℕ) : LabInj (prSpec dI) := by
  intro w w' a a' b b' h
  have h' : finProdFinEquiv (finProdFinEquiv (w, a), b) = finProdFinEquiv (finProdFinEquiv (w', a'), b') := h
  have h1 := finProdFinEquiv.injective h'
  have h2 := finProdFinEquiv.injective (Prod.mk.inj h1).1
  exact ⟨(Prod.mk.inj h2).1, (Prod.mk.inj h2).2, (Prod.mk.inj h1).2⟩

lemma prSpec_twoUse (dI : ℕ) : TwoUse (prSpec dI) prc where
  mat k := Subsingleton.elim _ _
  tr0 := rfl
  tr1 := rfl
  σ0 := rfl
  σ1 := rfl
  Φ0 m u b := rfl
  Φ1 m u b := by simp [rdc]
  nonneg := prc_nonneg

/-- **Non-exchangeable channels** (`prSpec`: dO = 2, any dI ≥ 1, channel profile c = (1, 2)). The per-channel pivots
    are 1 and 2, the class pivot √(5/2) and the class coefficient √(5/2); the Ż term of channel a is c_a and the limit of
    channel a of the forward output is c_a. -/
theorem rect_zdot_profile (dI : ℕ) (hI : 0 < dI) :
    BlockPL (prSpec dI) ∧ BlockMomentFree (prSpec dI) ∧ LabInj (prSpec dI) ∧ (prSpec dI).outD 1 = 2 ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bInp (prSpec dI) 2 0 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    bChol (prSpec dI) 2 ⟨0, by omega⟩ 0 0 = 1 ∧ bChol (prSpec dI) 2 ⟨1, by omega⟩ 0 0 = 2 ∧
    cChol (prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) ∧ cZdotC (prSpec dI) 2 1 0 = Real.sqrt (5 / 2) ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bZdot (prSpec dI) 2 1 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    ∀ a : Fin ((prSpec dI).outD 1), blockLimit (prSpec dI) 2 (fun r => r 1 ((prSpec dI).chO 1 a)) = prc a := by
  have hu := prSpec_twoUse dI
  have hPL := prSpec_blockPL dI
  have hlab := prSpec_labInj dI
  have ho : (prSpec dI).outD 1 = 2 := rfl
  have hc : cChol (prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) := by
    rw [hu.cChol0, ho]
    norm_num [Finset.sum_range_succ, prc]
  refine ⟨hPL, fun k m m' u b => rfl, hlab, ho, fun a ξ => hu.bInp0 _ ξ, ?_, ?_, hc, ?_,
    fun a ξ => hu.bZdot1 hPL hlab hI a ξ, fun a => hu.blockLimit1 hPL hlab hI a⟩
  · rw [hu.bChol0]
    simp [prc]
  · rw [hu.bChol0]
    simp [prc]
  · rw [hu.cZdotC0 hPL hlab hI (by rw [ho]; norm_num) (by rw [hc]; positivity), hc]

end TensorEngine.Blocks
