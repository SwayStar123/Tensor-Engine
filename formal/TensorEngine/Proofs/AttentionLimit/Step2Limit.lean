/- **Step 2 of the attention limit as a theorem about the limit object** (area AttentionLimit, T14 part A).

   Setting of `Step2.lean`: S = d = T = 2 (two positions, two input dimensions, two SGD steps), orthonormal frozen tokens
   (x = identity), squared loss dl p f = f − y p. The limit moments `attnMomStar` of the attention program, read off the
   limit row map of the program (`Gram.lean`, `Gram2.lean`: the limit Gram table of the G-vars, evaluated from the
   Gaussian conditioning calculus of `MCalc.lean`; `Chain.lean`: the moments from the table), are, for y₀ ≠ 0:
   * the step-1 outputs f₁ and attention derivatives dP₁ of the closed form (`Step2.f1`, `Step2.dP1`),
   * the step-2 score `Step2.score2` (nonzero iff η ≠ 0, y₀ ≠ 0 and (1 − 3η/2) y₁ ≠ (3η/2) y₀),
   and the executed step-2 score converges in probability to it. -/
import TensorEngine.Proofs.AttentionLimit.GramEval

open Finset

noncomputable section

namespace TensorEngine.Programs.AttnNet.Step2L

open Gm2

variable (η : ℝ) (y : Fin 2 → ℝ)

lemma cc0_ne (hy : y 0 ≠ 0) : cc η y 0 ≠ 0 := by
  rw [cc_eq]
  exact neg_ne_zero.2 hy

/-- **The limit moments of blocks 0 and 1 and the step-2 score**, as `attnMomStar`. -/
theorem attnMomStar_step2 (hy : y 0 ≠ 0) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.sc 2 p q)) = Step2.score2 η y p q :=
  Ch.mm_sc2 (tbl0 η y) (tbl1 η y (cc0_ne η y hy)) (tbl2 η y (cc0_ne η y hy)) p q

/-- Every Gram entry consumed by the derivation is obtained from the executable table. -/
theorem step2_gram_executed (hy : y 0 ≠ 0) (e : GramQuery) :
    Ch.GT η y (queryTags e).1 (queryTags e).2 = gramEntry η y e :=
  gramEntry_sound η y hy e

theorem attnMomStar_f1 (hy : y 0 ≠ 0) (p : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.fm 1 p)) = Step2.f1 η y p :=
  Ch.mm_fm1 (tbl0 η y) (tbl1 η y (cc0_ne η y hy)) p

theorem attnMomStar_dP1 (hy : y 0 ≠ 0) (p q : Fin 2) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.dp 1 p q)) = Step2.dP1 η y p q :=
  Ch.mm_dp1 (tbl0 η y) (tbl1 η y (cc0_ne η y hy)) (tbl2 η y (cc0_ne η y hy)) p q

/-- **The executed step-2 score converges in probability to the closed form.** -/
theorem attn_exec_score2_limit (hy : y 0 ≠ 0) (p q : Fin 2) :
    CvP (fun n => matsLaw (nMat (numbering 2 2 2) 4) n)
      (fun n Ws => nSc (exSt Ch.xI η (Ch.dlY y) Ws (2 : Fin 3).val) (Htok Ch.xI η (Ch.dlY y) Ws) p q)
      (Step2.score2 η y p q) :=
  CvP.congr_lim (attnMomStar_step2 η y hy p q)
    (attn_exec_score_limit (x := Ch.xI) (η := η) (T := 2) (fun p => lip_sub (y p)) (2 : Fin 3) p q)

/-- The limit score is nonzero under the stated conditions. -/
theorem attnMomStar_step2_ne_zero (hy : y 0 ≠ 0) (hη : η ≠ 0)
    (hc : (1 - 3 * η / 2) * y 1 ≠ (3 * η / 2) * y 0) :
    attnMomStar 2 Ch.xI η (Ch.dlY y) ((numbering 2 2 2).idx (Tag.sc 2 1 0)) ≠ 0 := by
  rw [attnMomStar_step2 η y hy]
  exact Step2.score2_ne_zero η y hη hy hc

end TensorEngine.Programs.AttnNet.Step2L

end
