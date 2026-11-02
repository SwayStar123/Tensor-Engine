/- **Step 2 of the attention limit as a theorem about the limit object** (area AttentionLimit), for every S and every
   frozen token matrix x (token Gram G = x xᵀ; repeated one-hot tokens included).

   Setting: S positions, inputs x_p ∈ ℝ^d, T = 2 SGD steps, squared loss dl p f = f − y p, any target y (no pivot
   hypothesis). The limit moments `attnMomStar` of the attention program, read off the limit row map (`Gram2`,
   `Gram3`: the limit Gram table of the G-vars from the Gaussian conditioning calculus; `Chain`: the moments from the
   table), are the closed forms of `Step2G` at G: the step-1 outputs f₁ and attention derivatives dP₁, and the
   step-2 score `Step2G.score2`; the executed step-2 score converges in probability to it. Orthonormal tokens are
   G = `Step2G.δ`; S = 2 is the corollary in the closed forms of `Step2`. -/
import TensorEngine.Proofs.AttentionLimit.Gram3

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2L

open Gm2

section Tokens

variable {S d : ℕ} (x : Fin S → Fin d → ℝ) (η : ℝ) (y : Fin S → ℝ)

/-- **The step-2 score of the limit** is `Step2G.score2` at the token Gram. -/
theorem attnMomStar_sc2 (p q : Fin S) :
    attnMomStar 2 x η (Ch.dlY y) ((numbering S d 2).idx (Tag.sc 2 p q)) = Step2G.score2 (Gx x) η y p q :=
  Ch.mm_sc2 (stage0 x η y) (stage1 x η y) (stage2 x η y) p q

/-- The step-1 limit scores vanish: attention is still uniform after one step. -/
theorem attnMomStar_sc1 (p q : Fin S) :
    attnMomStar 2 x η (Ch.dlY y) ((numbering S d 2).idx (Tag.sc 1 p q)) = 0 :=
  Ch.mm_sc1 (stage0 x η y) p q

theorem attnMomStar_f1 (p : Fin S) :
    attnMomStar 2 x η (Ch.dlY y) ((numbering S d 2).idx (Tag.fm 1 p)) = Step2G.f1 (Gx x) η y p :=
  Ch.mm_fm1 (stage0 x η y) (stage1 x η y) p

theorem attnMomStar_dP1 (p q : Fin S) :
    attnMomStar 2 x η (Ch.dlY y) ((numbering S d 2).idx (Tag.dp 1 p q)) = Step2G.dP1 (Gx x) η y p q :=
  Ch.mm_dp1 (stage0 x η y) (stage1 x η y) (stage2 x η y) p q

/-- **The executed step-2 score converges in probability to the closed form.** -/
theorem attn_exec_score2_limit (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S d 2) 4) n)
      (fun _ Ws => nSc (exSt x η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok x η (Ch.dlY y) Ws) p q)
      (Step2G.score2 (Gx x) η y p q) :=
  CvP.congr_lim (attnMomStar_sc2 x η y p q)
    (attn_exec_score_limit (x := x) (η := η) (T := 2) (fun p => Programs.GenX.lip_sub (y p)) (2 : Fin 3) p q)

/-- **A repeated-token witness** (S = 3, tokens (0, 0, 1), η = 1/2, target e₀): the last position's limit score on
    itself is 1/3 and on both positions of the repeated token -1/3, and the executed score converges to 1/3. -/
theorem step2_witness_rep :
    attnMomStar 2 Step2G.xRep (1 / 2) (Ch.dlY Step2G.e03) ((numbering 3 2 2).idx (Tag.sc 2 2 2)) = 1 / 3 ∧
    attnMomStar 2 Step2G.xRep (1 / 2) (Ch.dlY Step2G.e03) ((numbering 3 2 2).idx (Tag.sc 2 2 0)) = -1 / 3 ∧
    attnMomStar 2 Step2G.xRep (1 / 2) (Ch.dlY Step2G.e03) ((numbering 3 2 2).idx (Tag.sc 2 2 1)) = -1 / 3 ∧
    CvP (fun n => matsLaw (nMat (numbering 3 2 2) 4) n)
      (fun _ Ws => nSc (exSt Step2G.xRep (1 / 2) (Ch.dlY Step2G.e03) Ws (2 : Fin 3).val)
        (Htok Step2G.xRep (1 / 2) (Ch.dlY Step2G.e03) Ws) 2 2) (1 / 3) := by
  obtain ⟨h22, h20, h21⟩ := Step2G.score2_rep
  rw [← Ch.Gx_xRep] at h22 h20 h21
  exact ⟨(attnMomStar_sc2 _ _ _ 2 2).trans h22, (attnMomStar_sc2 _ _ _ 2 0).trans h20,
    (attnMomStar_sc2 _ _ _ 2 1).trans h21, CvP.congr_lim h22 (attn_exec_score2_limit _ _ _ 2 2)⟩

end Tokens

/-! ### Orthonormal tokens: G = δ -/

variable {S : ℕ} (η : ℝ) (y : Fin S → ℝ)

theorem attnMomStar_sc2_δ (p q : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.sc 2 p q)) = Step2G.score2 Step2G.δ η y p q := by
  rw [attnMomStar_sc2, Ch.Gx_xI]

theorem attnMomStar_f1_δ (p : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.fm 1 p)) = Step2G.f1 Step2G.δ η y p := by
  rw [attnMomStar_f1, Ch.Gx_xI]

theorem attnMomStar_dP1_δ (p q : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.dp 1 p q)) = Step2G.dP1 Step2G.δ η y p q := by
  rw [attnMomStar_dP1, Ch.Gx_xI]

theorem attn_exec_score2_limit_δ (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S S 2) 4) n)
      (fun _ Ws => nSc (exSt Ch.xI η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok Ch.xI η (Ch.dlY y) Ws) p q)
      (Step2G.score2 Step2G.δ η y p q) := by
  simpa only [Ch.Gx_xI] using attn_exec_score2_limit Ch.xI η y p q

/-- The Gram table at orthonormal tokens. -/
theorem gramTable_δ (e : Ch.GramQuery S S) :
    Ch.GT Ch.xI η y (Ch.queryTags e).1 (Ch.queryTags e).2 = Ch.gramEntry η y Step2G.δ e := by
  rw [gramTable Ch.xI η y e, Ch.Gx_xI]

/-- The limit score is nonzero under the factorised conditions. -/
theorem attnMomStar_sc2_ne_zero (p q : Fin S) (hη : η ≠ 0) (hc : Step2G.c1 Step2G.δ η y p ≠ 0) (hP : Step2G.P p q ≠ 0)
    (hg : Step2G.g y q ≠ ∑ q', Step2G.g y q' * Step2G.P p q') :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.sc 2 p q)) ≠ 0 := by
  rw [attnMomStar_sc2_δ]
  exact Step2G.score2_ne_zero η y p q hη hc hP hg

/-- The witness at position 2 (S ≥ 3, η = 1/2, target e₀): the limit score₂(2, 1) is 1/12 and the executed score
    converges in probability to it. -/
theorem step2_witness3 {S : ℕ} (hS : 3 ≤ S) :
    attnMomStar 2 Ch.xI (1 / 2) (Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0)
        ((numbering S S 2).idx (Tag.sc 2 ⟨2, hS⟩ ⟨1, by omega⟩)) = 1 / 12 ∧
    CvP (fun n => matsLaw (nMat (numbering S S 2) 4) n)
      (fun _ Ws => nSc (exSt Ch.xI (1 / 2) (Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0) Ws (2 : Fin 3).val)
        (Htok Ch.xI (1 / 2) (Ch.dlY fun p : Fin S => if p.val = 0 then 1 else 0) Ws) ⟨2, hS⟩ ⟨1, by omega⟩)
      (1 / 12) := by
  refine ⟨(attnMomStar_sc2_δ _ _ _ _).trans (Step2G.score2_witness3 hS), ?_⟩
  exact CvP.congr_lim (Step2G.score2_witness3 hS) (attn_exec_score2_limit_δ _ _ _ _)

/-! ### S = 2 in the closed forms of `Step2` -/

theorem attnMomStar_sc2_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.sc 2 p q)) = Step2.score2 η y p q :=
  (attnMomStar_sc2_δ η y p q).trans (Step2G.score2_two η y p q)

theorem attnMomStar_f1_two (y : Fin 2 → ℝ) (p : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.fm 1 p)) = Step2.f1 η y p :=
  (attnMomStar_f1_δ η y p).trans (Step2G.f1_two η y p)

theorem attnMomStar_dP1_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.dp 1 p q)) = Step2.dP1 η y p q :=
  (attnMomStar_dP1_δ η y p q).trans (Step2G.dP1_two η y p q)

theorem attn_exec_score2_limit_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    CvP (fun n => matsLaw (nMat (numbering 2 2 2) 4) n)
      (fun _ Ws => nSc (exSt Ch.xI η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok Ch.xI η (Ch.dlY y) Ws) p q)
      (Step2.score2 η y p q) :=
  CvP.congr_lim (Step2G.score2_two η y p q) (attn_exec_score2_limit_δ η y p q)

end TensorEngine.Programs.AttnNet.Step2L

end
