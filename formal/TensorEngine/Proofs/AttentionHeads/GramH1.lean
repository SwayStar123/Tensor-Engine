/- The step-2 setting of the multi-head program, block 1: the trained embedding output H_1p = u_p − η Σ_(h,k) bz^k_h,0p,
   the G-vars of the step-1 forward uses of W_k^h (Gaussian part plus, for W_V, the Ż term −η gV_0 = −η Σ P G^h) and
   of W_O^h (Ż term −2η (M c₀)_p v₀), the moments ⟨H_0, H_1⟩ = δ, the step-1 scores 0 (attention still uniform),
   ⟨A_0, A_1⟩ = M, the step-1 outputs f₁ = -4 H η M c₀ and ⟨gy_0, gy_1⟩ = c₀ c₁. -/
import TensorEngine.Proofs.AttentionHeads.GramH0

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Hs

open Programs.AttnNet (bs Regular WellOrdered sameBefore oppBefore nIns pMat pTr lip_sub cls_ne_of_use)
open Programs.AttnNet.Gm Programs.AttnNet.RE Fz
open Programs.AttnNet.Step2G (P M c0 g)
open Programs.AttnNet.Ch (xI dlY)

variable {H S : ℕ} (η : ℝ) (y : Fin S → ℝ)

local notation "NN" => numbering H S S 2
local notation "ZZ" => ZF (numbering H S S 2) (SP H η y)
local notation "γ" => gauss (numbering H S S 2) (SP H η y)
local notation "EV" => ev (numbering H S S 2)
local notation "GT" => Gt (numbering H S S 2) (SP H η y)
local notation "MS" => mm H η y
local notation "SD" => sdF xI η (dlY y) (mm H η y)
local notation "COV" => cov (numbering H S S 2) (SP H η y)
local notation "INS" => ins (numbering H S S 2) (SP H η y)
local notation "BIL" => bil (numbering H S S 2) (SP H η y)

/-! ### The forms of the moments -/

section Forms

variable (m : Tag H S S 2 → ℝ)

lemma pa_gh (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pa (Tag.gh t r p' p) m = (sdF xI η (dlY y) m r).Hf p' := if_pos h
lemma pb_gh (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pb (Tag.gh t r p' p) m = (sdF xI η (dlY y) m t).Hf p := if_pos h
lemma pa_aa (hd : Fin H) (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pa (Tag.aa hd t r p' p) m = (sdF xI η (dlY y) m r).A hd p' := if_pos h
lemma pb_aa (hd : Fin H) (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pb (Tag.aa hd t r p' p) m = (sdF xI η (dlY y) m t).A hd p := if_pos h
lemma pa_yy (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pa (Tag.yy t r p' p) m = (sdF xI η (dlY y) m r).gy p' := if_pos h
lemma pb_yy (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pb (Tag.yy t r p' p) m = (sdF xI η (dlY y) m t).gy p := if_pos h
lemma pa_zz (k : Fin 3) (hd : Fin H) (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pa (Tag.zz k hd t r p' p) m = (sdF xI η (dlY y) m r).gZ k hd p' := if_pos h
lemma pb_zz (k : Fin 3) (hd : Fin H) (t r : Fin (2 + 1)) (p' p : Fin S) (h : r.val < t.val) :
    (SP H η y).pb (Tag.zz k hd t r p' p) m = (sdF xI η (dlY y) m t).gZ k hd p := if_pos h

end Forms

/-- Sums over the heads and the three matrices of W_k^h at which only one term survives. -/
lemma sum_hk_single (F : Fin H → Fin 3 → ℝ) (k : Fin 3) (hd : Fin H)
    (hF : ∀ h' k', (h', k') ≠ (hd, k) → F h' k' = 0) : ∑ h', ∑ k', F h' k' = F hd k := by
  rw [Finset.sum_eq_single hd (fun h' _ hh => Finset.sum_eq_zero fun k' _ => hF h' k' (by simp [hh])) (by simp),
    Finset.sum_eq_single k (fun k' _ hk => hF hd k' (by simp [hk])) (by simp)]

lemma sum_delta' {M : Type*} [AddCommMonoid M] [Module ℝ M] (f : Fin S → M) (p : Fin S) :
    ∑ p', (if p = p' then (1 : ℝ) else 0) • f p' = f p := by
  simp

/-! ### The embedding output of step 1 -/

lemma Hf1 (p : Fin S) : (SD 1).Hf p = bs (Tag.emb p) - η • ∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd 0 p) := by
  simp only [sdF1_Hf MS 1 0 rfl rfl, h0_xI, Gx_xI, sdF0_gH MS 0 rfl, sum_delta']

lemma cov_Hf1 (p : Fin S) (k : Fin 3) (hd : Fin H) (t : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).Hf p) (Tag.bz k hd t r) = -η * γ (Tag.bz k hd 0 p) (Tag.bz k hd t r) := by
  rw [Hf1, cov_sub, cov_smul, cov_ev (hR2 η y) (hW2 η y) (Z_emb η y p), bs_apply, if_neg (by simp), cov_sum, zero_sub]
  simp_rw [cov_sum, fun hd' k' => cov_ev (hR2 η y) (hW2 η y) (Z_bz0 η y k' hd' p)]
  rw [sum_hk_single _ k hd fun h' k' hne => gauss_off η y (by
    simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj, Fin.castSucc_inj]
    rintro ⟨rfl, rfl⟩
    exact hne rfl)]
  ring

/-- **The step-1 forward uses of W_k^h**: Gaussian part plus −η times the step-0 backward signal into W_k^h. -/
lemma Z_fz1 (k : Fin 3) (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz k hd 1 p) ζ = EV (γ (Tag.fz k hd 1 p)) ζ + -η * INS ((SD 0).gZ k hd p) ζ := by
  have h := Z_gauss (hR2 η y) (hW2 η y) (Tag.fz k hd 1 p) (Finset.univ : Finset (Fin 1)) (fun _ => Tag.bz k hd 0 p)
    (fun _ => -η) (fun _ _ => (mem_oppBefore_fz xI η (dlY y)).2 ⟨0, p, rfl, by decide⟩)
    (fun _ _ => cst_use η y _ (by simp [attnUse])) (fun u hu => by
      obtain ⟨t', r, rfl, ht⟩ := (mem_oppBefore_fz xI η (dlY y)).1 hu
      rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
      exact (cov_Hf1 η y p k hd t' r).trans (by simp)) ζ
  rw [h, Fin.sum_univ_one]
  rfl

/-- The coordinates of the step-0 backward signal into W_V^h: gV_0 = Σ_p'' P_p''p G-var(bo_0p''). -/
def gV0 (hd : Fin H) (p : Fin S) : Tag H S S 2 → ℝ := ∑ p'', P p'' p • γ (Tag.bo hd 0 p'')

lemma ins_gV0 (hd : Fin H) (p : Fin S) (ζ) : INS ((SD 0).gZ 2 hd p) ζ = EV (gV0 η y hd p) ζ := by
  rw [sdF0_gV MS 0 rfl, ins_sum, gV0, ev_sum]
  refine Finset.sum_congr rfl fun p'' _ => ?_
  rw [ins_smul, ins_bs, Z_bo0 η y hd p'' ζ, ev_smul, pw0]

lemma ins_gQK0 (k : Fin 3) (hk : k ≠ 2) (hd : Fin H) (p : Fin S) (ζ) : INS ((SD 0).gZ k hd p) ζ = 0 := by
  fin_cases k <;> simp only [Fin.reduceFinMk] at hk ⊢
  · rw [sdF0_gQ MS 0 rfl, ins_sum]
    simp [dS0, ins_zero]
  · rw [sdF0_gK MS 0 rfl, ins_sum]
    simp [dS0, ins_zero]
  · exact absurd rfl hk

lemma Z_fzQK1 (k : Fin 3) (hk : k ≠ 2) (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz k hd 1 p) ζ = EV (γ (Tag.fz k hd 1 p)) ζ := by
  rw [Z_fz1, ins_gQK0 η y k hk, mul_zero, add_zero]

lemma Z_fzV1 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fz 2 hd 1 p) ζ = EV (γ (Tag.fz 2 hd 1 p) - η • gV0 η y hd p) ζ := by
  rw [Z_fz1, ins_gV0, ev_sub, ev_smul]
  ring

/-! ### Moments of block 1 -/

lemma bil_emb_bz0 (p' : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    BIL (bs (Tag.emb p')) (bs (Tag.bz k hd 0 p)) = 0 := by
  rw [bil_single, GT_ev η y (Z_emb η y p') (Z_bz0 η y k hd p), lin_bs, gauss_off η y (by simp [attnUse])]

lemma bil_emb_emb (p' p : Fin S) : BIL (bs (Tag.emb p')) (bs (Tag.emb p)) = if p' = p then 1 else 0 := by
  rw [bil_single, GT_ev η y (Z_emb η y p') (Z_emb η y p), lin_bs, bs_apply]
  simp

theorem mm_gh10 (p' p : Fin S) : MS (Tag.gh 1 0 p' p) = if p' = p then 1 else 0 := by
  rw [mm_bil, pa_gh _ _ _ _ _ _ _ (by decide), pb_gh _ _ _ _ _ _ _ (by decide), sdF0_Hf MS 0 rfl, h0_xI, Hf1,
    bil_sub_right, bil_smul_right, bil_emb_emb]
  simp only [bil_sum_right, bil_emb_bz0, Finset.sum_const_zero, mul_zero, sub_zero]

/-- The inputs of the step-1 uses of W_k^h read the backward signals of step 0 with weight δ. -/
lemma Z1 (k : Fin 3) (hd : Fin H) (p : Fin S) : (SD 1).Z k hd p = bs (Tag.fz k hd 1 p) - η • (SD 0).gZ k hd p := by
  simp only [sdF1_Z MS 1 0 rfl rfl, mm_gh10, Programs.AttnNet.Ch.sum_delta]

theorem mm_sc1 (hd : Fin H) (p q : Fin S) : MS (Tag.sc hd 1 p q) = 0 := by
  rw [mm_bil]
  show BIL ((SD 1).Z 0 hd p) ((SD 1).Z 1 hd q) = 0
  rw [Z1, Z1, sdF0_gQ MS 0 rfl, sdF0_gK MS 0 rfl]
  simp only [dS0, zero_smul, Finset.sum_const_zero, smul_zero, sub_zero]
  rw [bil_single, GT_ev η y (Z_fzQK1 η y 0 (by decide) hd p) (Z_fzQK1 η y 1 (by decide) hd q),
    lin_gg η y (by simp [attnUse, wi_inj])]

lemma pw1 (hd : Fin H) (p q : Fin S) : pw MS 1 hd p q = P p q := pw_eq_P η y 1 (mm_sc1 η y) hd p q

end TensorEngine.Programs.Heads.Hs

end
