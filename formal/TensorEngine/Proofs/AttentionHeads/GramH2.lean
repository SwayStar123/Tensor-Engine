/- The step-2 setting of the multi-head program, the backward pass of block 1: the step-1 attention derivatives
   dP₁ = -4 η c₁ g in every head (so dS₁ = `Step2H.dS1`), the moments ⟨gZ_0, gZ_1⟩, and the G-vars of the step-1
   transposed uses of W_k^h: Gaussian parts, plus for W_V the Ż term -2η (Pᵀ c₁)_p Σ_q g_q u_q along the embedding
   columns (the step-1 backward signal reaches the embedding through W_Vᵀ W_V / n). -/
import TensorEngine.Proofs.AttentionHeads.GramH1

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
local notation "C1" => Step2H.c1 H η y

/-! ### dP₁ -/

lemma gam_bo01 (hd : Fin H) (p'' p : Fin S) :
    GamA NN (SP H η y) (Tag.bo hd 0 p'') (Tag.bo hd 1 p) = c0 y p'' * C1 p := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    ← mm_yy η y p'' p, mm_bil, pa_yy _ _ _ _ _ _ _ (by decide), pb_yy _ _ _ _ _ _ _ (by decide)]
  rfl

lemma lin_fz20_gV0 (hd : Fin H) (q' q : Fin S) : lin (gV0 η y hd q) (γ (Tag.fz 2 hd 0 q')) = 0 := by
  rw [lin_gV0_left]
  exact Finset.sum_eq_zero fun p'' _ => by rw [lin_gg η y (by simp [attnUse, wi_inj]), mul_zero]

lemma G_bo1_fz21 (hd : Fin H) (p q : Fin S) : GT (Tag.bo hd 1 p) (Tag.fz 2 hd 1 q) = -2 * η * C1 p * g y q := by
  rw [GT_ev η y (fun ζ => Z_bo1 η y hd p ζ) (fun ζ => Z_fzV1 η y hd q ζ)]
  simp only [lin_add, lin_sum, lin_smul]
  rw [lin_comm, lin_sub, lin_smul, lin_comm, lin_gg η y (by simp [attnUse, wi_inj]), lin_comm, lin_gV0_left]
  simp only [fun q' => lin_comm (γ (Tag.fz 2 hd 0 q')) (γ (Tag.fz 2 hd 1 q) - η • gV0 η y hd q), lin_sub, lin_smul]
  simp only [fun q' => lin_comm (γ (Tag.fz 2 hd 1 q)) (γ (Tag.fz 2 hd 0 q')), fun q' => lin_comm (gV0 η y hd q)
    (γ (Tag.fz 2 hd 0 q')), lin_fz20_gV0, fun q' => lin_gg_eq η y (a := Tag.fz 2 hd 1 q) (b := Tag.fz 2 hd 0 q')
    (by simp [attnUse]) (by simp [attnUse]), gam_fz10, fun p'' => lin_gg_eq η y (a := Tag.bo hd 0 p'')
    (b := Tag.bo hd 1 p) (by simp [attnUse]) (by simp [attnUse]), gam_bo01]
  simp only [mul_zero, sub_zero, mul_ite, mul_one, Finset.sum_ite_eq, Finset.mem_univ, if_true, g, Finset.mul_sum]
  rw [zero_sub, ← Finset.sum_neg_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun p' _ => by ring

lemma G_bo1_bo0 (hd : Fin H) (p p'' : Fin S) : GT (Tag.bo hd 1 p) (Tag.bo hd 0 p'') = c0 y p'' * C1 p := by
  rw [GT_ev η y (fun ζ => Z_bo1 η y hd p ζ) (Z_bo0 η y hd p''), lin_add, lin_sum,
    lin_gg_eq η y (a := Tag.bo hd 0 p'') (b := Tag.bo hd 1 p) (by simp [attnUse]) (by simp [attnUse]), gam_bo01]
  simp only [lin_smul, lin_sum, lin_gg η y (show attnUse (Tag.bo hd 0 p'' : Tag H S S 2) ≠ attnUse (Tag.fz 2 hd 0 _)
    by simp [attnUse, wi_inj]), mul_zero, Finset.sum_const_zero, add_zero]

lemma gA1 (hd : Fin H) (p : Fin S) :
    (SD 1).gA hd p = bs (Tag.bo hd 1 p) - η • ∑ p', (c0 y p' * C1 p) • ∑ q, P p' q • bs (Tag.fz 2 hd 0 q) := by
  simp only [sdF1_gA MS 1 0 rfl rfl, mm_yy, A0]

lemma ZV1 (hd : Fin H) (q : Fin S) : (SD 1).Z 2 hd q = bs (Tag.fz 2 hd 1 q) - η • ∑ p'', P p'' q • bs (Tag.bo hd 0 p'') := by
  simp only [Z1, sdF0_gV MS 0 rfl, pw0]

/-- **The step-1 attention derivatives** dP₁ = -4 η c₁ g, in every head. -/
theorem mm_dp1 (hd : Fin H) (p q : Fin S) : MS (Tag.dp hd 1 p q) = Step2H.dP1 H η y p q := by
  rw [mm_bil]
  show BIL ((SD 1).gA hd p) ((SD 1).Z 2 hd q) = _
  rw [gA1, ZV1]
  simp only [bil_sub_left, bil_sub_right, bil_smul_left, bil_smul_right, bil_sum_left, bil_sum_right, bil_single,
    G_bo1_fz21, G_bo1_bo0, G_fz20_fz21, G_fz20_bo0, mul_zero, Finset.sum_const_zero, sub_zero, mul_ite, mul_one]
  simp only [Finset.sum_ite_eq, Finset.mem_univ, if_true, Step2H.dP1, g, Finset.mul_sum]
  rw [← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun p' _ => by ring

lemma dS1_eq (hd : Fin H) (p q : Fin S) : dSF MS 1 hd p q = Step2H.dS1 H η y p q := by
  simp only [dSF, pw1, mm_dp1, Step2H.dS1]


/-! ### ⟨gZ_0, gZ_1⟩ -/

lemma G_bo0_bo1 (hd : Fin H) (p'' p : Fin S) : GT (Tag.bo hd 0 p'') (Tag.bo hd 1 p) = c0 y p'' * C1 p := by
  rw [Programs.AttnNet.Ch.Gt_symm, G_bo1_bo0]

lemma G_bo0_fz20 (hd : Fin H) (p'' q : Fin S) : GT (Tag.bo hd 0 p'') (Tag.fz 2 hd 0 q) = 0 := by
  rw [Programs.AttnNet.Ch.Gt_symm, G_fz20_bo0]

theorem mm_zz (k : Fin 3) (hd : Fin H) (p' p : Fin S) :
    MS (Tag.zz k hd 1 0 p' p) = if k = 2 then g y p' * Step2H.pc1 H η y p else 0 := by
  rw [mm_bil, pa_zz _ _ _ _ _ _ _ _ _ (by decide), pb_zz _ _ _ _ _ _ _ _ _ (by decide)]
  fin_cases k <;> simp only [Fin.reduceFinMk]
  · rw [sdF0_gQ MS 0 rfl]
    simp [dS0, bil_zero_left]
  · rw [sdF0_gK MS 0 rfl]
    simp [dS0, bil_zero_left]
  · rw [sdF0_gV MS 0 rfl, sdF_gV]
    simp only [gA1, pw0, pw1, bil_sum_left, bil_sum_right, bil_smul_left, bil_smul_right, bil_sub_right, bil_single,
      G_bo0_bo1, G_bo0_fz20, mul_zero, Finset.sum_const_zero, sub_zero, if_true, g, Step2H.pc1, Finset.sum_mul,
      Finset.mul_sum]
    exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

/-! ### The step-1 transposed uses of W_k^h -/

lemma cov_gA1 (hd : Fin H) (r0 : Fin S) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).gA hd r0) (Tag.fz 2 hd t' r)
      = -2 * η * C1 r0 * ∑ q, g y q * γ (Tag.fz 2 hd 0 q) (Tag.fz 2 hd t' r) := by
  rw [gA1, cov_sub, cov_ev (hR2 η y) (hW2 η y) (fun ζ => Z_bo1 η y hd r0 ζ), cov_smul, cov_sum, Pi.add_apply,
    gauss_off η y (by simp [attnUse, wi_inj]), zero_add, Finset.sum_apply]
  simp only [cov_smul, cov_sum, fun q => cov_ev (hR2 η y) (hW2 η y) (Z_fz0 η y 2 hd q), Pi.smul_apply,
    Finset.sum_apply, smul_eq_mul, g, Finset.sum_mul, Finset.mul_sum]
  rw [← Finset.sum_sub_distrib, Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun b _ => by ring

/-- **The step-1 transposed uses of W_V^h**: Gaussian part plus -2η (Pᵀ c₁)_p Σ_q g_q u_q. -/
lemma Z_bzV1 (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.bz 2 hd 1 p) ζ
      = EV (γ (Tag.bz 2 hd 1 p) + ∑ q, (-2 * η * Step2H.pc1 H η y p * g y q) • bs (Tag.emb q)) ζ := by
  rw [Z_gauss (hR2 η y) (hW2 η y) (Tag.bz 2 hd 1 p) (Finset.univ : Finset (Fin S)) (fun q => Tag.fz 2 hd 0 q)
    (fun q => -2 * η * Step2H.pc1 H η y p * g y q)
    (fun q _ => (mem_oppBefore_bz xI η (dlY y)).2 ⟨0, q, rfl, by decide⟩)
    (fun _ _ => cst_use η y _ (by simp [attnUse])) (fun u hu => by
      obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_bz xI η (dlY y)).1 hu
      rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
      show COV ((SD 1).gZ 2 hd p) _ = _
      rw [sdF_gV, cov_sum]
      simp only [pw1, cov_smul, cov_gA1, Step2H.pc1, Finset.sum_mul, Finset.mul_sum]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring) ζ, ev_add, ev_sum]
  congr 1
  refine Finset.sum_congr rfl fun q _ => ?_
  show _ * INS ((SD 0).Hf q) ζ = _
  rw [sdF0_Hf MS 0 rfl, h0_xI, ins_bs, Z_emb η y q ζ, ev_smul]

lemma cov_Z11 (hd : Fin H) (q : Fin S) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).Z 1 hd q) (Tag.fz 0 hd t' r) = 0 := by
  rw [Z1, sdF0_gK MS 0 rfl, cov_sub, cov_ev (hR2 η y) (hW2 η y) (Z_fzQK1 η y 1 (by decide) hd q),
    gauss_off η y (by simp [attnUse, wi_inj])]
  simp [dS0, cov_zero]

lemma cov_Z01 (hd : Fin H) (q : Fin S) (t' : Fin (2 + 1)) (r : Fin S) :
    COV ((SD 1).Z 0 hd q) (Tag.fz 1 hd t' r) = 0 := by
  rw [Z1, sdF0_gQ MS 0 rfl, cov_sub, cov_ev (hR2 η y) (hW2 η y) (Z_fzQK1 η y 0 (by decide) hd q),
    gauss_off η y (by simp [attnUse, wi_inj])]
  simp [dS0, cov_zero]

/-- The step-1 transposed uses of W_Q^h and W_K^h are their Gaussian parts. -/
lemma Z_bzQK1 (k : Fin 3) (hk : k ≠ 2) (hd : Fin H) (p : Fin S) (ζ) :
    ZZ (Tag.bz k hd 1 p) ζ = EV (γ (Tag.bz k hd 1 p)) ζ := by
  refine Z_gauss0 (hR2 η y) (hW2 η y) _ (fun u hu => ?_) ζ
  obtain ⟨t', r, rfl, -⟩ := (mem_oppBefore_bz xI η (dlY y)).1 hu
  rw [cxA_cov (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse]))]
  show COV ((SD 1).gZ k hd p) _ = 0
  fin_cases k <;> simp only [Fin.reduceFinMk] at hk ⊢
  · rw [sdF_gQ, cov_sum]
    simp [cov_smul, cov_Z11]
  · rw [sdF_gK, cov_sum]
    simp [cov_smul, cov_Z01]
  · exact absurd rfl hk

end TensorEngine.Programs.Heads.Hs

end
