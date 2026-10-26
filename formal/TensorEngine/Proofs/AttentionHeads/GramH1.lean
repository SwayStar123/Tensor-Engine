/- The step-2 setting of the multi-head program, block 1: the trained embedding output H_1p = u_p − η Σ_(h,k) bz^k_h,0p,
   the G-vars of the step-1 forward uses of W_k^h (Gaussian part plus, for W_V, the Ż term −η gV_0 = −η Σ P G^h) and
   of W_O^h (Ż term −2η (M c₀)_p v₀), the moments ⟨H_0, H_1⟩ = δ, the step-1 scores 0 (attention still uniform),
   ⟨A_0, A_1⟩ = M, the step-1 outputs f₁ = -4 H η M c₀ and ⟨gy_0, gy_1⟩ = c₀ c₁. -/
import TensorEngine.Proofs.AttentionHeads.GramH0
import TensorEngine.Proofs.AttentionHeads.Step2H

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


/-! ### The step-1 forward uses of W_O^h -/

lemma bil_bz0_emb (p' : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    BIL (bs (Tag.bz k hd 0 p)) (bs (Tag.emb p')) = 0 := by
  rw [bil_comm, bil_emb_bz0]

/-- The step-1 and step-0 forward uses of W_k^h read orthonormal inputs: ⟨H_1q, H_0q'⟩ = δ. -/
lemma gam_fz10 (k : Fin 3) (hd : Fin H) (q q' : Fin S) :
    GamA NN (SP H η y) (Tag.fz k hd 1 q) (Tag.fz k hd 0 q') = if q = q' then 1 else 0 := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse]))]
  show BIL ((SD 1).Hf q) ((SD 0).Hf q') = _
  rw [Hf1, sdF0_Hf MS 0 rfl, h0_xI, bil_sub_left, bil_smul_left, bil_emb_emb]
  simp only [bil_sum_left, bil_bz0_emb, Finset.sum_const_zero, mul_zero, sub_zero]

lemma lin_gV0_left (hd : Fin H) (q : Fin S) (α : Tag H S S 2 → ℝ) :
    lin (gV0 η y hd q) α = ∑ p'', P p'' q * lin (γ (Tag.bo hd 0 p'')) α := by
  rw [lin_comm, gV0, lin_sum]
  exact Finset.sum_congr rfl fun p'' _ => by rw [lin_smul, lin_comm]

lemma G_fz20_fz21 (hd : Fin H) (q' q : Fin S) :
    GT (Tag.fz 2 hd 0 q') (Tag.fz 2 hd 1 q) = if q = q' then 1 else 0 := by
  rw [GT_ev η y (Z_fz0 η y 2 hd q') (fun ζ => Z_fzV1 η y hd q ζ), lin_comm, lin_sub, lin_smul,
    lin_comm (γ (Tag.fz 2 hd 1 q)) (γ (Tag.fz 2 hd 0 q')),
    lin_gg_eq η y (a := Tag.fz 2 hd 1 q) (b := Tag.fz 2 hd 0 q') (by simp [attnUse]) (by simp [attnUse]), gam_fz10,
    lin_comm, lin_gV0_left]
  simp [lin_gg η y (show attnUse (Tag.bo hd 0 _ : Tag H S S 2) ≠ attnUse (Tag.fz 2 hd 0 q') by simp [attnUse, wi_inj,
    castSucc_ne_three])]

lemma G_fz20_bo0 (hd : Fin H) (q' p'' : Fin S) : GT (Tag.fz 2 hd 0 q') (Tag.bo hd 0 p'') = 0 := by
  rw [GT_ev η y (Z_fz0 η y 2 hd q') (Z_bo0 η y hd p''), lin_gg η y (by simp [attnUse, wi_inj])]

lemma A0 (hd : Fin H) (p : Fin S) : (SD 0).A hd p = ∑ q, P p q • bs (Tag.fz 2 hd 0 q) := by
  simp only [sdF_A', sdF0_Z MS 0 rfl, pw0]

lemma A1 (hd : Fin H) (p : Fin S) :
    (SD 1).A hd p = ∑ q, P p q • (bs (Tag.fz 2 hd 1 q) - η • ∑ p'', P p'' q • bs (Tag.bo hd 0 p'')) := by
  simp only [sdF_A', Z1, sdF0_gV MS 0 rfl, pw0, pw1]

theorem mm_aa (hd : Fin H) (p' p : Fin S) : MS (Tag.aa hd 1 0 p' p) = M p' p := by
  rw [mm_bil, pa_aa _ _ _ _ _ _ _ _ (by decide), pb_aa _ _ _ _ _ _ _ _ (by decide), A0, A1]
  simp only [bil_sum_left, bil_sum_right, bil_smul_left, bil_smul_right, bil_sub_right, bil_single, G_fz20_fz21,
    G_fz20_bo0, mul_zero, Finset.sum_const_zero, sub_zero, mul_ite, mul_one, Finset.sum_ite_eq, Finset.mem_univ,
    if_true, M]
  exact Finset.sum_congr rfl fun q _ => mul_comm _ _

/-- (M c₀)_p, the step-0 loss derivatives averaged by the attention Gram. -/
def mv (y : Fin S → ℝ) (p : Fin S) : ℝ := ∑ p'', M p p'' * c0 y p''

lemma cov_A1_bo0 (hd : Fin H) (p : Fin S) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).A hd p) (Tag.bo hd t' r) = ∑ p'', -2 * η * M p p'' * γ (Tag.bo hd 0 p'') (Tag.bo hd t' r) := by
  rw [A1, cov_sum]
  have hv : ∀ q, COV (bs (Tag.fz 2 hd 1 q) - η • ∑ p'', P p'' q • bs (Tag.bo hd 0 p'')) (Tag.bo hd t' r)
      = -2 * η * ∑ p'', P p'' q * γ (Tag.bo hd 0 p'') (Tag.bo hd t' r) := fun q => by
    rw [cov_sub, cov_smul, cov_ev (hR2 η y) (hW2 η y) (fun ζ => Z_fzV1 η y hd q ζ), cov_sum, Pi.sub_apply,
      Pi.smul_apply, gauss_off η y (by simp [attnUse, wi_inj]), gV0, Finset.sum_apply]
    simp only [cov_smul, fun p'' => cov_ev (hR2 η y) (hW2 η y) (Z_bo0 η y hd p''), Pi.smul_apply, smul_eq_mul]
    ring
  simp only [cov_smul, hv, M, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun p'' _ => Finset.sum_congr rfl fun q _ => by ring

/-- **The step-1 forward uses of W_O^h**: Gaussian part plus the Ż term −2η (M c₀)_p v₀. -/
lemma Z_fo1 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.fo hd 1 p) ζ = EV (γ (Tag.fo hd 1 p) + (-2 * η * mv y p) • bs Tag.rd) ζ := by
  rw [Z_gauss (hR2 η y) (hW2 η y) (Tag.fo hd 1 p) (Finset.univ : Finset (Fin S)) (fun p'' => Tag.bo hd 0 p'')
    (fun p'' => -2 * η * M p p'') (fun p'' _ => (mem_oppBefore_fo xI η (dlY y)).2 ⟨0, p'', rfl, by decide⟩)
    (fun _ _ => cst_use η y _ (by simp [attnUse])) (fun u hu => by
      obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_fo xI η (dlY y)).1 hu
      rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
      exact cov_A1_bo0 η y hd p t' r) ζ, ev_add, ev_smul]
  congr 1
  show ∑ p'', -2 * η * M p p'' * INS ((SD 0).gy p'') ζ = _
  simp only [sdF0_gy MS 0 rfl, c0_eq, ins_smul, ins_bs, Z_rd η y ζ, mv, Finset.mul_sum, Finset.sum_mul]
  exact Finset.sum_congr rfl fun p'' _ => by ring


/-! ### The step-1 outputs -/

lemma v1 : (SD 1).v = bs Tag.rd - η • ∑ p', c0 y p' • ∑ hd, bs (Tag.fo hd 0 p') := by
  simp only [sdF1_v MS 1 0 rfl rfl, c0_eq, ytot, sdF0_Y MS 0 rfl]

lemma Y1 (hd : Fin H) (p : Fin S) :
    (SD 1).Y hd p = bs (Tag.fo hd 1 p) - η • ∑ p', M p' p • (c0 y p' • bs Tag.rd) := by
  simp only [sdF1_Y MS 1 0 rfl rfl, mm_aa, sdF0_gy MS 0 rfl, c0_eq]

lemma G_rd_rd : GT Tag.rd Tag.rd = 1 := by
  rw [GT_ev η y (Z_rd η y) (Z_rd η y), lin_bs, bs_apply, if_pos rfl]

lemma G_rd_fo0 (hd : Fin H) (p : Fin S) : GT Tag.rd (Tag.fo hd 0 p) = 0 := by
  rw [GT_ev η y (Z_rd η y) (Z_fo0 η y hd p), lin_bs, gauss_off η y (by simp [attnUse])]

lemma G_fo0_rd (hd : Fin H) (p : Fin S) : GT (Tag.fo hd 0 p) Tag.rd = 0 := by
  rw [GT_ev η y (Z_fo0 η y hd p) (Z_rd η y), lin_bs_left, gauss_off η y (by simp [attnUse])]

lemma G_rd_fo1 (hd : Fin H) (p : Fin S) : GT Tag.rd (Tag.fo hd 1 p) = -2 * η * mv y p := by
  rw [GT_ev η y (Z_rd η y) (fun ζ => Z_fo1 η y hd p ζ), lin_bs, Pi.add_apply, Pi.smul_apply,
    gauss_off η y (by simp [attnUse]), bs_apply, if_pos rfl]
  ring

lemma gam_fo10 (hd : Fin H) (p p' : Fin S) :
    GamA NN (SP H η y) (Tag.fo hd 1 p) (Tag.fo hd 0 p') = M p' p := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    bil_comm, ← mm_aa η y hd p' p, mm_bil, pa_aa _ _ _ _ _ _ _ _ (by decide), pb_aa _ _ _ _ _ _ _ _ (by decide)]
  rfl

lemma G_fo0_fo1 (hd' hd : Fin H) (p' p : Fin S) :
    GT (Tag.fo hd' 0 p') (Tag.fo hd 1 p) = if hd' = hd then M p' p else 0 := by
  rw [GT_ev η y (Z_fo0 η y hd' p') (fun ζ => Z_fo1 η y hd p ζ), lin_comm, lin_add, lin_smul, lin_bs,
    gauss_off η y (by simp [attnUse]), mul_zero, add_zero, lin_comm]
  split_ifs with h
  · subst h
    rw [lin_gg_eq η y (by simp [attnUse]) (by simp [attnUse]), gam_fo10]
  · exact lin_gg η y (by simp [attnUse, wi_inj, Ne.symm h])

/-- **The step-1 outputs** f₁ = -4 H η M c₀. -/
theorem mm_fm1 (p : Fin S) : MS (Tag.fm 1 p) = Step2H.f1 H η y p := by
  rw [mm_bil]
  show BIL (SD 1).v (ytot (SD 1) p) = _
  rw [ytot, v1, bil_sum_right]
  simp only [Y1, bil_sub_left, bil_sub_right, bil_smul_left, bil_smul_right, bil_sum_left, bil_sum_right, bil_single,
    G_rd_rd, G_rd_fo1, G_fo0_fo1, G_fo0_rd, mul_zero, Finset.sum_const_zero, sub_zero, mul_one, mul_ite,
    Finset.sum_ite_eq', Finset.mem_univ, if_true]
  simp only [Step2H.f1, mv, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.mul_sum]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine Finset.sum_congr rfl fun p' _ => ?_
  rw [Programs.AttnNet.Ch.M_comm p p']
  ring

/-- The loss derivative at step 1. -/
lemma c1_eq (p : Fin S) : dlY y p (MS (Tag.fm 1 p)) = Step2H.c1 H η y p := by
  rw [mm_fm1]
  rfl

theorem mm_yy (p' p : Fin S) : MS (Tag.yy 1 0 p' p) = c0 y p' * Step2H.c1 H η y p := by
  rw [mm_bil, pa_yy _ _ _ _ _ _ _ (by decide), pb_yy _ _ _ _ _ _ _ (by decide), sdF0_gy MS 0 rfl, sdF_gy', c0_eq,
    c1_eq, v1]
  simp only [bil_smul_left, bil_smul_right, bil_sub_right, bil_sum_right, bil_single, G_rd_rd, G_rd_fo0, mul_zero,
    Finset.sum_const_zero, sub_zero]
  ring

/-! ### The step-1 transposed uses of W_O^h -/

lemma cov_gy1 (hd : Fin H) (p : Fin S) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).gy p) (Tag.fo hd t' r)
      = ∑ p', -η * Step2H.c1 H η y p * c0 y p' * γ (Tag.fo hd 0 p') (Tag.fo hd t' r) := by
  rw [sdF_gy', c1_eq, v1, cov_smul, cov_sub, cov_ev (hR2 η y) (hW2 η y) (Z_rd η y), bs_apply, if_neg (by simp),
    zero_sub, cov_smul, cov_sum]
  have h : ∀ p', COV (c0 y p' • ∑ hd', bs (Tag.fo hd' 0 p')) (Tag.fo hd t' r)
      = c0 y p' * γ (Tag.fo hd 0 p') (Tag.fo hd t' r) := fun p' => by
    rw [cov_smul, cov_sum, Finset.sum_eq_single hd (fun h' _ hh => by
        rw [cov_ev (hR2 η y) (hW2 η y) (Z_fo0 η y h' p'), gauss_off η y (by simp [attnUse, wi_inj, Ne.symm hh])])
      (by simp), cov_ev (hR2 η y) (hW2 η y) (Z_fo0 η y hd p')]
  simp only [h, Finset.mul_sum]
  rw [← Finset.sum_neg_distrib, Finset.mul_sum]
  exact Finset.sum_congr rfl fun p' _ => by ring

/-- **The step-1 transposed uses of W_O^h**: Gaussian part plus the Ż term −η c₁_p Σ_p' c₀_p' A_0p'. -/
lemma Z_bo1 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.bo hd 1 p) ζ = EV (γ (Tag.bo hd 1 p)
      + ∑ p', (-η * Step2H.c1 H η y p * c0 y p') • ∑ q, P p' q • γ (Tag.fz 2 hd 0 q)) ζ := by
  rw [Z_gauss (hR2 η y) (hW2 η y) (Tag.bo hd 1 p) (Finset.univ : Finset (Fin S)) (fun p' => Tag.fo hd 0 p')
    (fun p' => -η * Step2H.c1 H η y p * c0 y p')
    (fun p' _ => (mem_oppBefore_bo xI η (dlY y)).2 ⟨0, p', rfl, by decide⟩)
    (fun _ _ => cst_use η y _ (by simp [attnUse])) (fun u hu => by
      obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_bo xI η (dlY y)).1 hu
      rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
      exact cov_gy1 η y hd p t' r) ζ, ev_add, ev_sum]
  congr 1
  refine Finset.sum_congr rfl fun p' _ => ?_
  show _ * INS ((SD 0).A hd p') ζ = _
  rw [A0, ins_sum, ev_smul, ev_sum]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  rw [ins_smul, ins_bs, Z_fz0 η y 2 hd q ζ, ev_smul]

end TensorEngine.Programs.Heads.Hs

end
