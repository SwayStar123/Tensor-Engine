/- The step-2 setting of the multi-head program: the Gram ⟨H_1r, H_2p⟩ of the trained embedding outputs of steps 1 and 2.
   H_2p = u_p − η Σ_(h,k) bz^k_h,0p − η gH_1p with gH_1p = Σ_(h,k) (bz^k_h,1p − η Σ ⟨gZ_0, gZ_1⟩ u): only W_V reaches
   the embedding (dS₀ = 0), ⟨u_r, bz^V_h,1p⟩ = -2η (Pᵀ c₁)_p g_r (the step-1 backward signal through W_Vᵀ W_V / n),
   ⟨bz^V_h,0r, bz^V_h,0p⟩ = g_r g_p and ⟨bz^V_h,0r, bz^V_h,1p⟩ = g_r (Pᵀ c₁)_p, so
   Γ(p, r) = δ + η² H g_r (g_p + 4 (Pᵀ c₁)_p) = `Step2H.Gam`. -/
import TensorEngine.Proofs.AttentionHeads.GramH2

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
local notation "BIL" => bil (numbering H S S 2) (SP H η y)
local notation "PC" => Step2H.pc1 H η y

/-- A sum over heads and the three matrices of a term that only W_V contributes. -/
lemma sum_hk_V (X : ℝ) : ∑ _hd : Fin H, ∑ k : Fin 3, (if k = 2 then X else 0) = H * X := by
  simp [Fin.sum_univ_three]

/-! ### The Gram entries of the embedding outputs -/

lemma G_emb_bz1 (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.emb r) (Tag.bz k hd 1 p) = if k = 2 then -2 * η * PC p * g y r else 0 := by
  by_cases hk : k = 2
  · subst hk
    rw [if_pos rfl, GT_ev η y (Z_emb η y r) (fun ζ => Z_bzV1 η y hd p ζ), lin_bs, Pi.add_apply,
      gauss_off η y (by simp [attnUse]), zero_add, Finset.sum_apply]
    simp [bs_apply]
  · rw [if_neg hk, GT_ev η y (Z_emb η y r) (fun ζ => Z_bzQK1 η y k hk hd p ζ), lin_bs,
      gauss_off η y (by simp [attnUse])]

lemma gam_bzV00 (hd : Fin H) (p r : Fin S) :
    GamA NN (SP H η y) (Tag.bz 2 hd 0 p) (Tag.bz 2 hd 0 r) = g y p * g y r := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse]))]
  show BIL ((SD 0).gZ 2 hd p) ((SD 0).gZ 2 hd r) = _
  simp only [sdF0_gV MS 0 rfl, pw0, bil_sum_left, bil_sum_right, bil_smul_left, bil_smul_right, bil_single]
  have hG : ∀ a b : Fin S, GT (Tag.bo hd 0 a) (Tag.bo hd 0 b) = c0 y a * c0 y b := fun a b => by
    rw [GT_ev η y (Z_bo0 η y hd a) (Z_bo0 η y hd b), lin_gg_eq η y (by simp [attnUse]) (by simp [attnUse]),
      GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse]))]
    show BIL ((SD 0).gy b) ((SD 0).gy a) = _
    rw [sdF0_gy MS 0 rfl, sdF0_gy MS 0 rfl, bil_smul_left, bil_smul_right, bil_single, G_rd_rd, c0_eq, c0_eq]
    ring
  simp only [hG, g, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

lemma gam_bzV10 (hd : Fin H) (p r : Fin S) :
    GamA NN (SP H η y) (Tag.bz 2 hd 1 p) (Tag.bz 2 hd 0 r) = g y r * PC p := by
  have h := mm_zz η y 2 hd r p
  rw [if_pos rfl] at h
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ (by simp [attnUse])),
    bil_comm, ← h, mm_bil, pa_zz _ _ _ _ _ _ _ _ _ (by decide), pb_zz _ _ _ _ _ _ _ _ _ (by decide)]
  rfl

lemma gam_bzQK0 (k : Fin 3) (hk : k ≠ 2) (hd : Fin H) (p : Fin S) (a : Tag H S S 2) (ha : attnUse a ≠ none) :
    GamA NN (SP H η y) (Tag.bz k hd 0 p) a = 0 := by
  rw [GamA_eq (hR2 η y) (hW2 η y) _ _ (cst_use η y _ (by simp [attnUse])) (cst_use η y _ ha)]
  show BIL ((SD 0).gZ k hd p) _ = 0
  fin_cases k <;> simp only [Fin.reduceFinMk] at hk ⊢
  · simp [sdF0_gQ MS 0 rfl, dS0, bil_zero_left]
  · simp [sdF0_gK MS 0 rfl, dS0, bil_zero_left]
  · exact absurd rfl hk

/-- The Gram of the step-0 transposed uses of the W_k^h: g_r g_p for W_V of one head, 0 otherwise. -/
lemma G_bz0_bz0 (k' : Fin 3) (h' : Fin H) (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.bz k' h' 0 r) (Tag.bz k hd 0 p) = if (h', k') = (hd, k) ∧ k = 2 then g y r * g y p else 0 := by
  rw [GT_ev η y (Z_bz0 η y k' h' r) (Z_bz0 η y k hd p)]
  by_cases he : (h', k') = (hd, k)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    rw [lin_gg_eq η y (by simp [attnUse]) (by simp [attnUse])]
    by_cases hk : k' = 2
    · subst hk
      rw [gam_bzV00, if_pos ⟨rfl, rfl⟩, mul_comm]
    · rw [gam_bzQK0 η y k' hk _ _ _ (by simp [attnUse]), if_neg (fun h => hk h.2)]
  · rw [lin_gg η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
      Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl), if_neg (fun h => he h.1)]

/-- The Gram of a step-0 and a step-1 transposed use of the W_k^h: g_r (Pᵀ c₁)_p for W_V of one head. -/
lemma G_bz0_bz1 (k' : Fin 3) (h' : Fin H) (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.bz k' h' 0 r) (Tag.bz k hd 1 p) = if (h', k') = (hd, k) ∧ k = 2 then g y r * PC p else 0 := by
  by_cases hk : k = 2
  · subst hk
    rw [GT_ev η y (Z_bz0 η y k' h' r) (fun ζ => Z_bzV1 η y hd p ζ), lin_comm, lin_add, lin_sum]
    simp only [lin_smul, lin_bs, fun x => gauss_off η y (a := Tag.bz k' h' 0 r) (c := Tag.emb x)
      (by simp [attnUse]), mul_zero, Finset.sum_const_zero, add_zero]
    by_cases he : (h', k') = (hd, 2)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      rw [lin_gg_eq η y (a := Tag.bz 2 h' 0 r) (b := Tag.bz 2 h' 1 p) (by simp [attnUse]) (by simp [attnUse]),
        gam_comm, gam_bzV10]
      simp
    · rw [lin_gg η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
        Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl), if_neg (fun h => he h.1)]
  · rw [if_neg (fun h => hk h.2), GT_ev η y (Z_bz0 η y k' h' r) (fun ζ => Z_bzQK1 η y k hk hd p ζ)]
    by_cases he : (h', k') = (hd, k)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      rw [lin_gg_eq η y (by simp [attnUse]) (by simp [attnUse]), gam_comm, gam_bzQK0 η y k' hk _ _ _ (by simp [attnUse])]
    · rw [lin_gg η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
        Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl)]

lemma sum_G00 (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    ∑ h', ∑ k', GT (Tag.bz k' h' 0 r) (Tag.bz k hd 0 p) = if k = 2 then g y r * g y p else 0 := by
  rw [sum_hk_single _ k hd fun h' k' hne => by rw [G_bz0_bz0, if_neg (fun h => hne h.1)], G_bz0_bz0]
  simp

lemma sum_G01 (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    ∑ h', ∑ k', GT (Tag.bz k' h' 0 r) (Tag.bz k hd 1 p) = if k = 2 then g y r * PC p else 0 := by
  rw [sum_hk_single _ k hd fun h' k' hne => by rw [G_bz0_bz1, if_neg (fun h => hne h.1)], G_bz0_bz1]
  simp

/-! ### The embedding output of step 2 and ⟨H_1, H_2⟩ -/

/-- The scaled gradient at the embedding output after step 1, in the step-2 setting. -/
lemma gH1 (p : Fin S) : (SD 1).gH p = ∑ hd, ∑ k : Fin 3, (bs (Tag.bz k hd 1 p)
    - η • ∑ p'', (if k = 2 then g y p'' * PC p else 0) • bs (Tag.emb p'')) := by
  simp only [sdF1_gH MS 1 0 rfl rfl, mm_zz, sdF0_Hf MS 0 rfl, h0_xI]

lemma Hf2 (p : Fin S) : (SD 2).Hf p = bs (Tag.emb p) - η • (∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd 0 p) + (SD 1).gH p) := by
  simp only [sdF2_Hf, h0_xI, Gx_xI, sdF0_gH MS 0 rfl, sum_delta']

/-- **The Gram of the trained embedding outputs of steps 1 and 2**: ⟨H_1r, H_2p⟩ = `Step2H.Gam` p r. -/
theorem mm_gh21 (r p : Fin S) : MS (Tag.gh 2 1 r p) = Step2H.Gam H η y p r := by
  rw [mm_bil, pa_gh _ _ _ _ _ _ _ (by decide), pb_gh _ _ _ _ _ _ _ (by decide), Hf1, Hf2, gH1]
  have hE : ∀ a : Fin S, BIL (bs (Tag.emb r)) (bs (Tag.emb a)) = if r = a then 1 else 0 := bil_emb_emb η y r
  have hEb : ∀ (k : Fin 3) (hd : Fin H), BIL (bs (Tag.emb r)) (bs (Tag.bz k hd 0 p)) = 0 :=
    fun k hd => bil_emb_bz0 η y r k hd p
  have hbE : ∀ (k : Fin 3) (hd : Fin H) (a : Fin S), BIL (bs (Tag.bz k hd 0 r)) (bs (Tag.emb a)) = 0 :=
    fun k hd a => bil_bz0_emb η y a k hd r
  simp only [bil_sub_left, bil_sub_right, bil_smul_left, bil_smul_right, bil_add_right, bil_sum_left,
    bil_sum_right, bil_single, hE, hEb, hbE, G_emb_bz1, sum_G00, sum_G01, mul_zero, Finset.sum_const_zero,
    sub_zero, zero_sub, mul_ite, mul_one, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  simp only [Fin.sum_univ_three, Fin.reduceEq, if_false, if_true, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, Step2H.Gam, Step2H.w]
  rw [show (if r = p then (1 : ℝ) else 0) = if p = r then 1 else 0 from by simp [eq_comm]]
  ring

end TensorEngine.Programs.Heads.Hs

end
