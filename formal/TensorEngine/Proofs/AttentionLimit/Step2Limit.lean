/- **Step 2 of the attention limit as a theorem about the limit object** (area AttentionLimit), for every S.

   Setting: S positions, d = S orthonormal frozen tokens (x = identity), T = 2 SGD steps, squared loss
   dl p f = f − y p, any target y (no pivot hypothesis). The limit moments `attnMomStar` of the attention program, read
   off the limit row map (`Gram2`, `Gram3`: the limit Gram table of the G-vars from the Gaussian conditioning calculus;
   `Chain`: the moments from the table), are the closed forms of `Step2G`: the step-1 outputs f₁ and attention
   derivatives dP₁, and the step-2 score `Step2G.score2`; the executed step-2 score converges in probability to it.
   S = 2 is the corollary in the closed forms of `Step2`. -/
import TensorEngine.Proofs.AttentionLimit.Gram3

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2L

open Gm2

variable {S : ℕ} (η : ℝ) (y : Fin S → ℝ)

/-- **The step-2 score of the limit** is `Step2G.score2`. -/
theorem attnMomStar_sc2 (p q : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.sc 2 p q)) = Step2G.score2 η y p q :=
  Ch.mm_sc2 (stage0 η y) (stage1 η y) (stage2 η y) p q

/-- The step-1 limit scores vanish: attention is still uniform after one step. -/
theorem attnMomStar_sc1 (p q : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.sc 1 p q)) = 0 :=
  Ch.mm_sc1 (stage0 η y) p q

theorem attnMomStar_f1 (p : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.fm 1 p)) = Step2G.f1 η y p :=
  Ch.mm_fm1 (stage0 η y) (stage1 η y) p

theorem attnMomStar_dP1 (p q : Fin S) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.dp 1 p q)) = Step2G.dP1 η y p q :=
  Ch.mm_dp1 (stage0 η y) (stage1 η y) (stage2 η y) p q

/-- **The executed step-2 score converges in probability to the closed form.** -/
theorem attn_exec_score2_limit (p q : Fin S) :
    CvP (fun n => matsLaw (nMat (numbering S S 2) 4) n)
      (fun _ Ws => nSc (exSt Ch.xI η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok Ch.xI η (Ch.dlY y) Ws) p q)
      (Step2G.score2 η y p q) :=
  CvP.congr_lim (attnMomStar_sc2 η y p q)
    (attn_exec_score_limit (x := Ch.xI) (η := η) (T := 2) (fun p => lip_sub (y p)) (2 : Fin 3) p q)

/-- The limit score is nonzero under the factorised conditions. -/
theorem attnMomStar_sc2_ne_zero (p q : Fin S) (hη : η ≠ 0) (hc : Step2G.c1 η y p ≠ 0) (hP : Step2G.P p q ≠ 0)
    (hg : Step2G.g y q ≠ ∑ q', Step2G.g y q' * Step2G.P p q') :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering S S 2).idx (Tag.sc 2 p q)) ≠ 0 := by
  rw [attnMomStar_sc2]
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
  refine ⟨(attnMomStar_sc2 _ _ _ _).trans (Step2G.score2_witness3 hS), ?_⟩
  exact CvP.congr_lim (Step2G.score2_witness3 hS) (attn_exec_score2_limit _ _ _ _)

/-! ### S = 2 in the closed forms of `Step2` -/

theorem attnMomStar_sc2_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.sc 2 p q)) = Step2.score2 η y p q :=
  (attnMomStar_sc2 η y p q).trans (Step2G.score2_two η y p q)

theorem attnMomStar_f1_two (y : Fin 2 → ℝ) (p : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.fm 1 p)) = Step2.f1 η y p :=
  (attnMomStar_f1 η y p).trans (Step2G.f1_two η y p)

theorem attnMomStar_dP1_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.dp 1 p q)) = Step2.dP1 η y p q :=
  (attnMomStar_dP1 η y p q).trans (Step2G.dP1_two η y p q)

theorem attn_exec_score2_limit_two (y : Fin 2 → ℝ) (p q : Fin 2) :
    CvP (fun n => matsLaw (nMat (numbering 2 2 2) 4) n)
      (fun _ Ws => nSc (exSt Ch.xI η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok Ch.xI η (Ch.dlY y) Ws) p q)
      (Step2.score2 η y p q) :=
  CvP.congr_lim (Step2G.score2_two η y p q) (attn_exec_score2_limit η y p q)

end TensorEngine.Programs.AttnNet.Step2L

end
