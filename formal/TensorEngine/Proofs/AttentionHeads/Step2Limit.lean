/- **Step 2 of multi-head attention with a trained embedding, as a theorem about the limit object** (area
   AttentionHeads), for every number of heads H, sequence length S and token matrix x (token Gram G = x xᵀ; repeated
   one-hot tokens included).

   Setting: S positions, inputs x_p ∈ ℝ^d, T = 2 SGD steps, squared loss dl p f = f − y p, any target y (no pivot
   hypothesis). The limit moments `hdMomStar` of the program `Programs.Heads.attnSpec`, read off the limit row map
   (`GramH0`-`GramH4`: every G-var is its Gaussian part plus Ż terms that are inputs of earlier opposite uses,
   `Gm.Z_gauss`; no Cholesky factor is computed), are the closed forms of `Step2H` at G: the step-1 outputs f₁, the
   step-1 attention derivatives dP₁ (every head), the Grams G = ⟨H_0, H_1⟩ and Γ = ⟨H_2, H_1⟩ of the trained
   embedding outputs, and the step-2 scores `Step2H.score2` of every head; the executed step-2 scores and the
   executed embedding Gram converge in probability to them. Distinct one-hot tokens (x = identity) are G = `δ`. -/
import TensorEngine.Proofs.AttentionHeads.GramH4
import TensorEngine.Proofs.AttentionHeads.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.Heads.Hs

open Programs.AttnNet (nMat lip_sub)
open Programs.AttnNet.Ch (xI dlY)

variable {H S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

local notation "MOM" => hdMomStar H 2 x η (dlY y)
set_option quotPrecheck false in
local notation "IDX" => (numbering H S d 2).idx

/-- The step-1 limit scores vanish in every head: attention is still uniform after one step. -/
theorem hd_sc1 (hd : Fin H) (p q : Fin S) : MOM (IDX (Tag.sc hd 1 p q)) = 0 := mm_sc1 x η y hd p q

theorem hd_f1 (p : Fin S) : MOM (IDX (Tag.fm 1 p)) = Step2H.f1 (Gx x) H η y p := mm_fm1 x η y p

theorem hd_dP1 (hd : Fin H) (p q : Fin S) : MOM (IDX (Tag.dp hd 1 p q)) = Step2H.dP1 (Gx x) H η y p q :=
  mm_dp1 x η y hd p q

/-- The trained embedding outputs of steps 0 and 1 have the token Gram in the limit; those of steps 1 and 2 do not. -/
theorem hd_gh10 (p' p : Fin S) : MOM (IDX (Tag.gh 1 0 p' p)) = Gx x p' p := mm_gh10 x η y p' p

theorem hd_gh21 (r p : Fin S) : MOM (IDX (Tag.gh 2 1 r p)) = Step2H.Gam (Gx x) H η y p r := mm_gh21 x η y r p

/-- **The step-2 score of every head of the limit** is `Step2H.score2` at the token Gram. -/
theorem hd_sc2 (hd : Fin H) (p q : Fin S) : MOM (IDX (Tag.sc hd 2 p q)) = Step2H.score2 (Gx x) H η y p q :=
  mm_sc2 x η y hd p q

/-- **The executed step-2 score of every head converges in probability to the closed form.** -/
theorem hd_exec_score2 (hd : Fin H) (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d 2) (4 * H)) n)
      (fun _ Ws => nSc hd (exSt x η (dlY y) Ws (2 : Fin 3).val) x p q) (Step2H.score2 (Gx x) H η y p q) :=
  CvP.congr_lim (hd_sc2 x η y hd p q)
    (heads_exec_score_limit (x := x) (η := η) (T := 2) (fun p => lip_sub (y p)) hd (2 : Fin 3) p q)

/-- The executed Gram of the trained embedding outputs of steps 1 and 2 converges to Γ. -/
theorem hd_exec_gram21 (r p : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering H S d 2) (4 * H)) n)
      (fun n Ws => (∑ i, nH (exSt x η (dlY y) Ws (1 : Fin 3).val) x r i
        * nH (exSt x η (dlY y) Ws (2 : Fin 3).val) x p i) / n) (Step2H.Gam (Gx x) H η y p r) :=
  CvP.congr_lim (hd_gh21 x η y r p)
    (heads_exec_gram_limit (x := x) (η := η) (T := 2) (fun p => lip_sub (y p)) (2 : Fin 3) (1 : Fin 3) (by decide) r p)

/-! ### Distinct one-hot tokens: G = δ -/

lemma Gx_xI : Gx (xI : Fin S → Fin S → ℝ) = Step2H.δ := by
  funext p p'
  simp [Gx, xI, Step2H.δ]

/-- For two positions and the target e₀ the step-2 score of every head is 2Hη³(60H²η³ − 15Hη² − 4) (it vanishes at
    one positive learning rate). -/
theorem hd_sc2_e0 (H : ℕ) (hd : Fin H) :
    hdMomStar H 2 xI η (dlY Step2H.e0) ((numbering H 2 2 2).idx (Tag.sc hd 2 1 0))
      = 2 * H * η ^ 3 * (60 * H ^ 2 * η ^ 3 - 15 * H * η ^ 2 - 4) := by
  rw [hd_sc2, Gx_xI, Step2H.score2_e0]

/-- **A nonzero witness for every number of heads** (S = 2, η = 1/2, target e₀): the limit score₂(1, 0) of every head
    is H (30 H² − 15 H − 16)/16 ≠ 0 and the executed score converges in probability to it. -/
theorem hd_witness (H : ℕ) (hH : 1 ≤ H) (hd : Fin H) :
    hdMomStar H 2 xI (1 / 2) (dlY Step2H.e0) ((numbering H 2 2 2).idx (Tag.sc hd 2 1 0))
        = H * (30 * H ^ 2 - 15 * H - 16) / 16 ∧
    (H * (30 * H ^ 2 - 15 * H - 16) / 16 : ℝ) ≠ 0 ∧
    CvP (fun n => matsLaw (nMat (numbering H 2 2 2) (4 * H)) n)
      (fun _ Ws => nSc hd (exSt xI (1 / 2) (dlY Step2H.e0) Ws (2 : Fin 3).val) xI 1 0)
      (H * (30 * H ^ 2 - 15 * H - 16) / 16) := by
  obtain ⟨hv, hne⟩ := Step2H.score2_witness H hH
  rw [← Gx_xI] at hv hne
  exact ⟨(hd_sc2 _ _ _ hd 1 0).trans hv, hv ▸ hne, CvP.congr_lim hv (hd_exec_score2 _ _ _ hd 1 0)⟩

/-! ### A repeated token -/

lemma Gx_xRep : Gx Step2H.xRep = Step2H.GRep := by
  funext p q
  fin_cases p <;> fin_cases q <;> simp [Gx, Fin.sum_univ_two, Step2H.xRep, Step2H.GRep]

/-- **A nonzero witness with a repeated token** (S = 3, tokens (0, 0, 1), η = 1/2, target e₀): for every number of
    heads the limit score of the last position on itself is 32 H (H² + 3)/81 ≠ 0, its scores on the two positions of
    the repeated token are equal, and the executed score converges in probability to the limit. -/
theorem hd_witness_rep (H : ℕ) (hH : 1 ≤ H) (hd : Fin H) :
    hdMomStar H 2 Step2H.xRep (1 / 2) (dlY Step2H.e03) ((numbering H 3 2 2).idx (Tag.sc hd 2 2 2))
        = 32 * H * (H ^ 2 + 3) / 81 ∧
    (32 * H * (H ^ 2 + 3) / 81 : ℝ) ≠ 0 ∧
    hdMomStar H 2 Step2H.xRep (1 / 2) (dlY Step2H.e03) ((numbering H 3 2 2).idx (Tag.sc hd 2 2 0))
      = hdMomStar H 2 Step2H.xRep (1 / 2) (dlY Step2H.e03) ((numbering H 3 2 2).idx (Tag.sc hd 2 2 1)) ∧
    CvP (fun n => matsLaw (nMat (numbering H 3 2 2) (4 * H)) n)
      (fun _ Ws => nSc hd (exSt Step2H.xRep (1 / 2) (dlY Step2H.e03) Ws (2 : Fin 3).val) Step2H.xRep 2 2)
      (32 * H * (H ^ 2 + 3) / 81) := by
  obtain ⟨hv, hne, heq⟩ := Step2H.score2_rep H hH
  rw [← Gx_xRep] at hv hne heq
  exact ⟨(hd_sc2 _ _ _ hd 2 2).trans hv, hv ▸ hne, (hd_sc2 _ _ _ hd 2 0).trans (heq.trans (hd_sc2 _ _ _ hd 2 1).symm),
    CvP.congr_lim hv (hd_exec_score2 _ _ _ hd 2 2)⟩

end TensorEngine.Programs.Heads.Hs

end
