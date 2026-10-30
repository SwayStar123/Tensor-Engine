/- The step-2 setting of the multi-head program, block 2: the step-2 forward uses of W_Q^h and W_K^h are their Gaussian
   parts (with Gram Γ against the step-1 uses, Γ = ⟨H_2, H_1⟩) plus the Ż term −η Σ_p' G_pp' gQ_1p' (resp. gK_1): the
   embedding update of step 1 carries −η Σ G W_Qᵀ gQ_1 into H_2, which W_Q maps back (W_Q W_Qᵀ / n ≈ I). With the W_Q
   update −η Σ Γ gQ_1 the step-2 query is Q_2 = G^Q − η (G + Γ) gQ_1, likewise K_2, so the step-2 score of every head
   is −η (Γ dS₁ G + G dS₁ Γᵀ + 2 Γ dS₁ Γᵀ) = `Step2H.score2`. -/
import TensorEngine.Proofs.AttentionHeads.GramH3

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Hs

open Programs.AttnNet (Gx Gx_comm)

open Programs.AttnNet (bs Regular WellOrdered sameBefore oppBefore nIns pMat pTr lip_sub cls_ne_of_use)
open Programs.AttnNet.Gm Programs.AttnNet.RE Fz
open Programs.AttnNet.Step2G (P c0 g)
open Programs.AttnNet.Ch (dlY)

variable {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

local notation "NN" => numbering H S d 2
local notation "ZZ" => ZF (numbering H S d 2) (SP H x η y)
local notation "γ" => gauss (numbering H S d 2) (SP H x η y)
local notation "EV" => ev (numbering H S d 2)
local notation "GT" => Gt (numbering H S d 2) (SP H x η y)
local notation "MS" => mm H x η y
local notation "SD" => sdF x η (dlY y) (mm H x η y)
local notation "COV" => cov (numbering H S d 2) (SP H x η y)
local notation "INS" => ins (numbering H S d 2) (SP H x η y)
local notation "BIL" => bil (numbering H S d 2) (SP H x η y)
local notation "D" => Step2H.dS1 (Gx x) H η y
local notation "Γ" => Step2H.Gam (Gx x) H η y
local notation "GG" => Gx x

/-! ### The step-1 backward signals into W_Q^h and W_K^h -/

lemma ins_gQ1 (hd : Fin H) (p : Fin S) (ζ) : INS ((SD 1).gZ 0 hd p) ζ = EV (∑ q, D p q • γ (Tag.fz 1 hd 1 q)) ζ := by
  rw [sdF_gQ, ins_sum, ev_sum]
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [ins_smul, Z1, ins_sub, ins_smul, ins_sum]
  simp only [ins_smul, ins_gQK0 x η y 1 (by decide), mul_zero, Finset.sum_const_zero]
  rw [ins_bs, Z_fzQK1 x η y 1 (by decide), ev_smul, dS1_eq]
  ring

lemma ins_gK1 (hd : Fin H) (p : Fin S) (ζ) : INS ((SD 1).gZ 1 hd p) ζ = EV (∑ p', D p' p • γ (Tag.fz 0 hd 1 p')) ζ := by
  rw [sdF_gK, ins_sum, ev_sum]
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [ins_smul, Z1, ins_sub, ins_smul, ins_sum]
  simp only [ins_smul, ins_gQK0 x η y 0 (by decide), mul_zero, Finset.sum_const_zero]
  rw [ins_bs, Z_fzQK1 x η y 0 (by decide), ev_smul, dS1_eq]
  ring

/-! ### The step-2 forward uses of W_Q^h and W_K^h -/

lemma cov_bz1 (k' : Fin 3) (h' : Fin H) (p : Fin S) (k : Fin 3) (hd : Fin H) (t' : Fin (2 + 1)) (r : Fin S) :
    COV (bs (Tag.bz k' h' 1 p)) (Tag.bz k hd t' r) = γ (Tag.bz k' h' 1 p) (Tag.bz k hd t' r) := by
  by_cases hk : k' = 2
  · subst hk
    rw [cov_ev (hR2 x η y) (hW2 x η y) (fun ζ => Z_bzV1 x η y h' p ζ), Pi.add_apply, Finset.sum_apply]
    simp [h0, Finset.sum_apply, bs_apply]
  · rw [cov_ev (hR2 x η y) (hW2 x η y) (fun ζ => Z_bzQK1 x η y k' hk h' p ζ)]

lemma cov_gH1 (p' : Fin S) (k : Fin 3) (hd : Fin H) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).gH p') (Tag.bz k hd t' r) = γ (Tag.bz k hd 1 p') (Tag.bz k hd t' r) := by
  rw [gH1, cov_sum]
  simp only [cov_sum, cov_sub, cov_smul, cov_bz1, cov_h0, lin_h0_bs x _ (Tag.bz k hd t' r) (fun c => by simp),
    mul_zero, Finset.sum_const_zero, sub_zero]
  rw [sum_hk_single _ k hd fun h' k' hne => gauss_off x η y (by
    simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj, Fin.castSucc_inj]
    rintro ⟨rfl, rfl⟩
    exact hne rfl)]

lemma cov_Hf2 (p : Fin S) (k : Fin 3) (hd : Fin H) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 2).Hf p) (Tag.bz k hd t' r) = ∑ p', -η * GG p p' * γ (Tag.bz k hd 0 p') (Tag.bz k hd t' r)
      + ∑ p', -η * GG p p' * γ (Tag.bz k hd 1 p') (Tag.bz k hd t' r) := by
  rw [Hf2, cov_sub, cov_smul, cov_add, cov_sum, cov_sum, cov_h0, lin_h0_bs x p _ (fun c => by simp), zero_sub]
  simp only [cov_smul, B0, cov_bz0_sum x η y _ k hd _ (by simp [attnUse] : attnUse (Tag.bz k hd t' r : Tag H S d 2) = _),
    cov_gH1, mul_add, Finset.mul_sum, neg_add, ← Finset.sum_neg_distrib]
  congr 1 <;> exact Finset.sum_congr rfl fun _ _ => by ring

lemma Z_fz2 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz k hd 2 p) ζ = EV (γ (Tag.fz k hd 2 p)) ζ + (∑ p', -η * GG p p' * INS ((SD 0).gZ k hd p') ζ
      + ∑ p', -η * GG p p' * INS ((SD 1).gZ k hd p') ζ) := by
  rw [Z_gauss (hR2 x η y) (hW2 x η y) (Tag.fz k hd 2 p) (Finset.univ : Finset (Fin 2 × Fin S))
    (fun j => Tag.bz k hd j.1.castSucc j.2) (fun j => -η * GG p j.2)
    (fun j _ => (mem_oppBefore_fz x η (dlY y)).2 ⟨j.1.castSucc, j.2, rfl, by have := j.1.isLt; simp; omega⟩)
    (fun _ _ => cst_use x η y _ (by simp [attnUse])) (fun u hu => by
      obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_fz x η (dlY y)).1 hu
      rw [cxA_cov (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])), Fintype.sum_prod_type,
        Fin.sum_univ_two]
      exact cov_Hf2 x η y p k hd t' r) ζ, Fintype.sum_prod_type, Fin.sum_univ_two]
  rfl

lemma Z_fzQ2 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz 0 hd 2 p) ζ = EV (γ (Tag.fz 0 hd 2 p) - η • ∑ p', GG p p' • ∑ q, D p' q • γ (Tag.fz 1 hd 1 q)) ζ := by
  rw [Z_fz2, ev_sub, ev_smul, ev_sum]
  simp only [ins_gQK0 x η y 0 (by decide), mul_zero, Finset.sum_const_zero, zero_add, ins_gQ1, ev_smul,
    Finset.mul_sum, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

lemma Z_fzK2 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz 1 hd 2 p) ζ = EV (γ (Tag.fz 1 hd 2 p) - η • ∑ p', GG p p' • ∑ p'', D p'' p' • γ (Tag.fz 0 hd 1 p'')) ζ := by
  rw [Z_fz2, ev_sub, ev_smul, ev_sum]
  simp only [ins_gQK0 x η y 1 (by decide), mul_zero, Finset.sum_const_zero, zero_add, ins_gK1, ev_smul,
    Finset.mul_sum, sub_eq_add_neg, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

/-! ### The Gram entries of the step-2 scores -/

lemma gam_fz21 (k : Fin 3) (hd : Fin H) (p r : Fin S) :
    GamA NN (SP H x η y) (Tag.fz k hd 2 p) (Tag.fz k hd 1 r) = Γ p r := by
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse])),
    bil_comm, ← mm_gh21 x η y r p, mm_bil, pa_gh _ _ _ _ _ _ _ _ (by decide), pb_gh _ _ _ _ _ _ _ _ (by decide)]
  rfl

lemma lin_QK1 (hd : Fin H) (q p : Fin S) : lin (γ (Tag.fz 1 hd 1 q)) (γ (Tag.fz 0 hd 1 p)) = 0 :=
  lin_gg x η y (by simp [attnUse, wi_inj])

lemma lin_KQ1 (hd : Fin H) (p q : Fin S) : lin (γ (Tag.fz 0 hd 1 p)) (γ (Tag.fz 1 hd 1 q)) = 0 :=
  lin_gg x η y (by simp [attnUse, wi_inj])

lemma G_fz02_fz01 (hd : Fin H) (p r : Fin S) : GT (Tag.fz 0 hd 2 p) (Tag.fz 0 hd 1 r) = Γ p r := by
  rw [GT_ev x η y (fun ζ => Z_fzQ2 x η y hd p ζ) (fun ζ => Z_fzQK1 x η y 0 (by decide) hd r ζ), lin_sub, lin_smul, lin_sum]
  simp only [lin_smul, lin_sum, lin_KQ1, mul_zero, Finset.sum_const_zero, sub_zero]
  rw [lin_gg_eq x η y (a := Tag.fz 0 hd 1 r) (b := Tag.fz 0 hd 2 p) (by simp [attnUse]) (by simp [attnUse]), gam_comm,
    gam_fz21]

lemma G_fz11_fz12 (hd : Fin H) (q' q : Fin S) : GT (Tag.fz 1 hd 1 q') (Tag.fz 1 hd 2 q) = Γ q q' := by
  rw [GT_ev x η y (fun ζ => Z_fzQK1 x η y 1 (by decide) hd q' ζ) (fun ζ => Z_fzK2 x η y hd q ζ), lin_comm, lin_sub, lin_smul,
    lin_sum]
  simp only [lin_smul, lin_sum, lin_QK1, mul_zero, Finset.sum_const_zero, sub_zero]
  rw [lin_gg_eq x η y (a := Tag.fz 1 hd 1 q') (b := Tag.fz 1 hd 2 q) (by simp [attnUse]) (by simp [attnUse]), gam_comm,
    gam_fz21]

lemma G_fz11_fz01 (hd : Fin H) (q p : Fin S) : GT (Tag.fz 1 hd 1 q) (Tag.fz 0 hd 1 p) = 0 := by
  rw [GT_ev x η y (fun ζ => Z_fzQK1 x η y 1 (by decide) hd q ζ) (fun ζ => Z_fzQK1 x η y 0 (by decide) hd p ζ),
    lin_comm, lin_QK1]

lemma G_fz02_fz12 (hd : Fin H) (p q : Fin S) : GT (Tag.fz 0 hd 2 p) (Tag.fz 1 hd 2 q)
    = -η * ∑ q'', GG q q'' * ∑ p'', D p'' q'' * Γ p p'' + -η * ∑ p', GG p p' * ∑ q', D p' q' * Γ q q' := by
  rw [GT_ev x η y (fun ζ => Z_fzQ2 x η y hd p ζ) (fun ζ => Z_fzK2 x η y hd q ζ)]
  simp only [lin_sub, lin_smul, lin_sum, lin_sub_left, lin_smul_left, lin_sum_left,
    lin_gg x η y (show attnUse (Tag.fz 1 hd 2 q : Tag H S d 2) ≠ attnUse (Tag.fz 0 hd 2 p) by simp [attnUse, wi_inj]),
    fun a => lin_gg_eq x η y (a := Tag.fz 0 hd 1 a) (b := Tag.fz 0 hd 2 p) (by simp [attnUse]) (by simp [attnUse]),
    fun a => lin_gg_eq x η y (a := Tag.fz 1 hd 2 q) (b := Tag.fz 1 hd 1 a) (by simp [attnUse]) (by simp [attnUse]),
    lin_KQ1, mul_zero, Finset.sum_const_zero, sub_zero, zero_sub]
  simp only [fun a => gam_comm (N := numbering H S d 2) (sp := SP H x η y) (Tag.fz 0 hd 1 a) (Tag.fz 0 hd 2 p),
    gam_fz21]
  ring

/-! ### The step-2 scores -/

lemma Z2Q (hd : Fin H) (p : Fin S) :
    (SD 2).Z 0 hd p = bs (Tag.fz 0 hd 2 p) - η • ∑ p', Γ p p' • ∑ q, D p' q • bs (Tag.fz 1 hd 1 q) := by
  simp only [sdF2_Z, sdF0_gQ MS 0 rfl, sdF0_gK MS 0 rfl, dS0, zero_smul, Finset.sum_const_zero, smul_zero, zero_add,
    sub_zero, sdF_gQ, Z1, mm_gh21, dS1_eq]

lemma Z2K (hd : Fin H) (q : Fin S) :
    (SD 2).Z 1 hd q = bs (Tag.fz 1 hd 2 q) - η • ∑ p', Γ q p' • ∑ p, D p p' • bs (Tag.fz 0 hd 1 p) := by
  simp only [sdF2_Z, sdF0_gQ MS 0 rfl, sdF0_gK MS 0 rfl, dS0, zero_smul, Finset.sum_const_zero, smul_zero, zero_add,
    sub_zero, sdF_gK, Z1, mm_gh21, dS1_eq]

/-- **The step-2 score of every head is `Step2H.score2`.** -/
theorem mm_sc2 (hd : Fin H) (p q : Fin S) : MS (Tag.sc hd 2 p q) = Step2H.score2 (Gx x) H η y p q := by
  rw [mm_bil]
  show BIL ((SD 2).Z 0 hd p) ((SD 2).Z 1 hd q) = _
  rw [Z2Q, Z2K]
  simp only [bil_sub_left, bil_sub_right, bil_smul_left, bil_smul_right, bil_sum_left, bil_sum_right, bil_single,
    G_fz02_fz12, G_fz02_fz01, G_fz11_fz12, G_fz11_fz01, mul_zero, Finset.sum_const_zero, sub_zero]
  have h1 : ∑ q'', GG q q'' * ∑ p'', D p'' q'' * Γ p p'' = ∑ r, ∑ s, Γ p r * D r s * GG s q := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun b _ => by rw [Gx_comm x b q]; ring
  have h2 : ∑ p', GG p p' * ∑ q', D p' q' * Γ q q' = ∑ r, ∑ s, GG p r * D r s * Γ q s := by
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have h3 : ∑ x, Γ p x * ∑ x1, D x x1 * Γ q x1 = ∑ r, ∑ s, Γ p r * D r s * Γ q s := by
    simp only [Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  have h4 : ∑ x, Γ q x * ∑ x1, D x1 x * Γ p x1 = ∑ r, ∑ s, Γ p r * D r s * Γ q s := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  rw [h1, h2, h3, h4, Step2H.score2]
  ring

end TensorEngine.Programs.Heads.Hs

end
