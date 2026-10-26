/- The step-2 setting of the multi-head program: the Gram ⟨H_1r, H_2p⟩ of the trained embedding outputs of steps 1 and 2.
   With B_0p = Σ_(h,k) bz^k_h,0p, H_1r = h0_r − η Σ G_rr' B_0r' and H_2p = h0_p − η Σ_p' G_pp' (B_0p' + gH_1p') with
   gH_1p = Σ_(h,k) (bz^k_h,1p − η Σ ⟨gZ_0, gZ_1⟩ h0): only W_V reaches the embedding (dS₀ = 0),
   ⟨h0_r, bz^V_h,1p⟩ = -2η (Pᵀ c₁)_p (G g)_r (the step-1 backward signal through W_Vᵀ W_V / n),
   ⟨bz^V_h,0r, bz^V_h,0p⟩ = g_r g_p and ⟨bz^V_h,0r, bz^V_h,1p⟩ = g_r (Pᵀ c₁)_p, so
   Γ(p, r) = G + η² H (G (g + 4 Pᵀ c₁))_p (G g)_r = `Step2H.Gam`. -/
import TensorEngine.Proofs.AttentionHeads.GramH2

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
local notation "BIL" => bil (numbering H S d 2) (SP H x η y)
local notation "PC" => Step2H.pc1 (Gx x) H η y
local notation "GG" => Gx x

/-! ### The Gram entries of the embedding outputs -/

lemma G_emb_bz1 (c : Fin d) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.emb c) (Tag.bz k hd 1 p) = if k = 2 then ∑ q, -2 * η * PC p * g y q * x q c else 0 := by
  by_cases hk : k = 2
  · subst hk
    rw [if_pos rfl, GT_ev x η y (Z_emb x η y c) (fun ζ => Z_bzV1 x η y hd p ζ), lin_bs, Pi.add_apply,
      gauss_off x η y (by simp [attnUse]), zero_add, Finset.sum_apply]
    simp [h0, Finset.sum_apply, bs_apply]
  · rw [if_neg hk, GT_ev x η y (Z_emb x η y c) (fun ζ => Z_bzQK1 x η y k hk hd p ζ), lin_bs,
      gauss_off x η y (by simp [attnUse])]

lemma bil_h0_bz1 (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    BIL (h0 x r) (bs (Tag.bz k hd 1 p)) = if k = 2 then -2 * η * PC p * Programs.AttnNet.Step2G.gG GG y r else 0 := by
  simp only [h0, bil_sum_left, bil_smul_left, bil_single, G_emb_bz1, mul_ite, mul_zero]
  split_ifs
  · simp only [Programs.AttnNet.Step2G.gG, Gx, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  · simp

lemma gam_bzV00 (hd : Fin H) (p r : Fin S) :
    GamA NN (SP H x η y) (Tag.bz 2 hd 0 p) (Tag.bz 2 hd 0 r) = g y p * g y r := by
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse]))]
  show BIL ((SD 0).gZ 2 hd p) ((SD 0).gZ 2 hd r) = _
  simp only [sdF0_gV MS 0 rfl, pw0, bil_sum_left, bil_sum_right, bil_smul_left, bil_smul_right, bil_single]
  have hG : ∀ a b : Fin S, GT (Tag.bo hd 0 a) (Tag.bo hd 0 b) = c0 y a * c0 y b := fun a b => by
    rw [GT_ev x η y (Z_bo0 x η y hd a) (Z_bo0 x η y hd b), lin_gg_eq x η y (by simp [attnUse]) (by simp [attnUse]),
      GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse]))]
    show BIL ((SD 0).gy b) ((SD 0).gy a) = _
    rw [sdF0_gy MS 0 rfl, sdF0_gy MS 0 rfl, bil_smul_left, bil_smul_right, bil_single, G_rd_rd, c0_eq, c0_eq]
    ring
  simp only [hG, g, Finset.sum_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

lemma gam_bzV10 (hd : Fin H) (p r : Fin S) :
    GamA NN (SP H x η y) (Tag.bz 2 hd 1 p) (Tag.bz 2 hd 0 r) = g y r * PC p := by
  have h := mm_zz x η y 2 hd r p
  rw [if_pos rfl] at h
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ (by simp [attnUse])),
    bil_comm, ← h, mm_bil, pa_zz _ _ _ _ _ _ _ _ _ _ (by decide), pb_zz _ _ _ _ _ _ _ _ _ _ (by decide)]
  rfl

lemma gam_bzQK0 (k : Fin 3) (hk : k ≠ 2) (hd : Fin H) (p : Fin S) (a : Tag H S d 2) (ha : attnUse a ≠ none) :
    GamA NN (SP H x η y) (Tag.bz k hd 0 p) a = 0 := by
  rw [GamA_eq (hR2 x η y) (hW2 x η y) _ _ (cst_use x η y _ (by simp [attnUse])) (cst_use x η y _ ha)]
  show BIL ((SD 0).gZ k hd p) _ = 0
  fin_cases k <;> simp only [Fin.reduceFinMk] at hk ⊢
  · simp [sdF0_gQ MS 0 rfl, dS0, bil_zero_left]
  · simp [sdF0_gK MS 0 rfl, dS0, bil_zero_left]
  · exact absurd rfl hk

/-- The Gram of the step-0 transposed uses of the W_k^h: g_r g_p for W_V of one head, 0 otherwise. -/
lemma G_bz0_bz0 (k' : Fin 3) (h' : Fin H) (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.bz k' h' 0 r) (Tag.bz k hd 0 p) = if (h', k') = (hd, k) ∧ k = 2 then g y r * g y p else 0 := by
  rw [GT_ev x η y (Z_bz0 x η y k' h' r) (Z_bz0 x η y k hd p)]
  by_cases he : (h', k') = (hd, k)
  · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
    rw [lin_gg_eq x η y (by simp [attnUse]) (by simp [attnUse])]
    by_cases hk : k' = 2
    · subst hk
      rw [gam_bzV00, if_pos ⟨rfl, rfl⟩, mul_comm]
    · rw [gam_bzQK0 x η y k' hk _ _ _ (by simp [attnUse]), if_neg (fun h => hk h.2)]
  · rw [lin_gg x η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
      Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl), if_neg (fun h => he h.1)]

/-- The Gram of a step-0 and a step-1 transposed use of the W_k^h: g_r (Pᵀ c₁)_p for W_V of one head. -/
lemma G_bz0_bz1 (k' : Fin 3) (h' : Fin H) (r : Fin S) (k : Fin 3) (hd : Fin H) (p : Fin S) :
    GT (Tag.bz k' h' 0 r) (Tag.bz k hd 1 p) = if (h', k') = (hd, k) ∧ k = 2 then g y r * PC p else 0 := by
  by_cases hk : k = 2
  · subst hk
    rw [GT_ev x η y (Z_bz0 x η y k' h' r) (fun ζ => Z_bzV1 x η y hd p ζ), lin_comm, lin_add, lin_sum]
    simp only [lin_smul, lin_gauss_h0 x η y (a := Tag.bz k' h' 0 r) (by simp [attnUse]), mul_zero,
      Finset.sum_const_zero, add_zero]
    by_cases he : (h', k') = (hd, 2)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      rw [lin_gg_eq x η y (a := Tag.bz 2 h' 0 r) (b := Tag.bz 2 h' 1 p) (by simp [attnUse]) (by simp [attnUse]),
        gam_comm, gam_bzV10]
      simp
    · rw [lin_gg x η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
        Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl), if_neg (fun h => he h.1)]
  · rw [if_neg (fun h => hk h.2), GT_ev x η y (Z_bz0 x η y k' h' r) (fun ζ => Z_bzQK1 x η y k hk hd p ζ)]
    by_cases he : (h', k') = (hd, k)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
      rw [lin_gg_eq x η y (by simp [attnUse]) (by simp [attnUse]), gam_comm, gam_bzQK0 x η y k' hk _ _ _ (by simp [attnUse])]
    · rw [lin_gg x η y (by simp only [attnUse, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true, wi_inj,
        Fin.castSucc_inj]; rintro ⟨rfl, rfl⟩; exact he rfl)]

/-! ### The embedding output of step 2 and ⟨H_1, H_2⟩ -/

/-- The step-0 backward signals into the embedding of all heads and matrices at position p. -/
def B0 (p : Fin S) : Tag H S d 2 → ℝ := ∑ hd, ∑ k : Fin 3, bs (Tag.bz k hd 0 p)

lemma Hf1B (r : Fin S) : (SD 1).Hf r = h0 x r - η • ∑ r', GG r r' • B0 r' := Hf1 x η y r

/-- The scaled gradient at the embedding output after step 1, in the step-2 setting. -/
lemma gH1 (p : Fin S) : (SD 1).gH p = ∑ hd, ∑ k : Fin 3, (bs (Tag.bz k hd 1 p)
    - η • ∑ p'', (if k = 2 then g y p'' * PC p else 0) • h0 x p'') := by
  simp only [sdF1_gH MS 1 0 rfl rfl, mm_zz, sdF0_Hf MS 0 rfl]

lemma Hf2 (p : Fin S) :
    (SD 2).Hf p = h0 x p - η • (∑ p', GG p p' • B0 p' + ∑ p', GG p p' • (SD 1).gH p') := by
  simp only [sdF2_Hf, sdF0_gH MS 0 rfl]
  rfl

lemma bil_h0_B0 (r p : Fin S) : BIL (h0 x r) (B0 p) = 0 := by
  simp only [B0, bil_sum_right, bil_h0_bz0, Finset.sum_const_zero]

lemma bil_B0_h0 (r p : Fin S) : BIL (B0 r) (h0 x p) = 0 := by
  rw [bil_comm, bil_h0_B0]

lemma sum_hk_two (f : ℝ) : ∑ _hd : Fin H, ∑ k : Fin 3, (if k = 2 then f else 0) = H * f := by
  simp

lemma bil_h0_gH1 (r p : Fin S) : BIL (h0 x r) ((SD 1).gH p) = -3 * η * H * PC p * Programs.AttnNet.Step2G.gG GG y r := by
  have hk : ∀ (hd : Fin H) (k : Fin 3), BIL (h0 x r) (bs (Tag.bz k hd 1 p)
      - η • ∑ p'', (if k = 2 then g y p'' * PC p else 0) • h0 x p'')
      = if k = 2 then -3 * η * PC p * Programs.AttnNet.Step2G.gG GG y r else 0 := fun hd k => by
    rw [bil_sub_right, bil_smul_right, bil_sum_right, bil_h0_bz1]
    split_ifs
    · have e : ∑ p'', BIL (h0 x r) ((g y p'' * PC p) • h0 x p'') = PC p * Programs.AttnNet.Step2G.gG GG y r := by
        simp only [bil_smul_right, bil_h0_h0, Programs.AttnNet.Step2G.gG, Finset.mul_sum]
        exact Finset.sum_congr rfl fun _ _ => by ring
      rw [e]
      ring
    · simp [bil_zero_right]
  rw [gH1]
  simp only [bil_sum_right, hk, sum_hk_two]
  ring

lemma bil_bz0_h0 (k : Fin 3) (hd : Fin H) (r p : Fin S) : BIL (bs (Tag.bz k hd 0 r)) (h0 x p) = 0 := by
  rw [bil_comm, bil_h0_bz0]

lemma bil_B0_B0 (r p : Fin S) : BIL (B0 r) (B0 p) = H * (g y r * g y p) := by
  simp only [B0, bil_sum_left, bil_sum_right, bil_single, G_bz0_bz0, Prod.mk.injEq, ite_and]
  simp

lemma bil_B0_gH1 (r p : Fin S) : BIL (B0 r) ((SD 1).gH p) = H * (g y r * PC p) := by
  rw [gH1]
  simp only [B0, bil_sum_left, bil_sum_right, bil_sub_right, bil_smul_right, bil_single, bil_bz0_h0, mul_zero,
    Finset.sum_const_zero, sub_zero, G_bz0_bz1, Prod.mk.injEq, ite_and]
  simp

/-- **The Gram of the trained embedding outputs of steps 1 and 2**: ⟨H_1r, H_2p⟩ = `Step2H.Gam` p r. -/
theorem mm_gh21 (r p : Fin S) : MS (Tag.gh 2 1 r p) = Step2H.Gam GG H η y p r := by
  rw [mm_bil, pa_gh _ _ _ _ _ _ _ _ (by decide), pb_gh _ _ _ _ _ _ _ _ (by decide), Hf1B, Hf2]
  simp only [bil_sub_left, bil_sub_right, bil_smul_left, bil_smul_right, bil_add_right, bil_sum_left, bil_sum_right,
    bil_h0_h0, bil_h0_B0, bil_h0_gH1, bil_B0_h0, bil_B0_B0, bil_B0_gH1, mul_zero, Finset.sum_const_zero, sub_zero,
    zero_sub]
  have hs : ∀ a : ℝ, ∑ r', GG r r' * (H * (g y r' * a)) = H * a * Programs.AttnNet.Step2G.gG GG y r := fun a => by
    simp only [Programs.AttnNet.Step2G.gG, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [hs, Step2H.Gam, Step2H.w, Gx_comm x r p, ← Finset.sum_add_distrib]
  rw [sub_eq_add_neg, Finset.mul_sum, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_neg_distrib]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

end TensorEngine.Programs.Heads.Hs

end
